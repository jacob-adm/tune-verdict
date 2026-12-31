# SPDX-License-Identifier: Apache-2.0
"""tune-verdict template against a stand-in llama-server program: the prompts, the scoring of tool
calls, what is refused, and that no server is left running."""
import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

try:
    from fixtures import ROOT, call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call
from tune_verdict import evalset, template

WINDOWS = os.name == "nt"
HANGUP = signal.SIGBREAK if WINDOWS else signal.SIGHUP
LIVE = [os.environ.get("TUNE_VERDICT_LLAMA_" + n) for n in ("GGUF", "TEMPLATE")]

# The stand-in "renders" TEMPLATE + the last message. It calls the tool rightly only when the
# prompt has no doubled braces, and a template with REFUSE raises on a message with "no".
SERVER = '''#!%s
import json, os, socketserver, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from tune_verdict.template import gguf_templates
a = sys.argv
def arg(n, d=None): return a[a.index(n) + 1] if n in a else d
if "--chat-template-file" in a: t = open(arg("--chat-template-file")).read()
else: t = gguf_templates(arg("--model"))["default"]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"pid": os.getpid(), "env": sorted(k for k in os.environ if k.startswith("LLAMA_")), "asked": None}) + "\\n")
if "BROKEN" in t: print("error: bad template"); sys.exit(3)
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def out(self, code, body):
        d = json.dumps(body).encode(); self.send_response(code)
        self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
    def do_GET(self):
        if self.path == "/props": return self.out(200, {"default_generation_settings": {"n_ctx": int(arg("--ctx-size"))}})
        self.out(200, {"data": [{"id": arg("--alias")}]})
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize": return self.out(200, {"tokens": list(b["content"])})
        said = b["messages"][-1]["content"]
        if "REFUSE" in t and "no" in said: return self.out(500, {"error": {"message": "refused!"}})
        if self.path == "/apply-template": return self.out(200, {"prompt": t.replace("SAME", "").replace("NOPARSE", "") + "\\n" + said})
        if "FAIL" in t and "2" in said: return self.out(500, {"error": {"message": "cannot parse the call"}})
        if "SLOW" in t: import time; time.sleep(60)
        with open(os.environ["FAKE_LOG"], "a") as f: f.write(json.dumps({"asked": said}) + "\\n")
        if "tools" in b and "{{" not in t and "NOPARSE" not in t:
            m = {"content": None, "tool_calls": [{"function": {"name": "timer", "arguments": json.dumps({"minutes": int(said.split()[-1])})}}]}
        else: m = {"content": "Paris" if "{{" not in t else "I cannot."}
        self.out(200, {"choices": [{"message": m, "finish_reason": "length" if "CUT" in t else "stop"}]})
class S(HTTPServer):
    def server_bind(self):  # HTTPServer's own looks up a host name, which took 37 s on some Macs
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]
S(("127.0.0.1", int(arg("--port"))), H).serve_forever()
''' % sys.executable

def gguf(templates, version=3):
    """A GGUF header: a token list, a number and the TEMPLATES by metadata key."""
    def text(value):
        return struct.pack("<Q", len(value.encode())) + value.encode()
    rows = [text("tokens") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("bc"),
            text("ids") + struct.pack("<IIQ3i", 9, 5, 3, 1, 2, 3), text("n") + struct.pack("<IQ", 10, 7)]
    rows += [text(k) + struct.pack("<I", 8) + text(v) for k, v in templates.items()]
    return b"GGUF" + struct.pack("<IQQ", version, 0, len(rows)) + b"".join(rows)


TIMER = [{"type": "function", "function": {"name": "timer", "parameters": {"type": "object"}}}]


def tool_item(i, **more):
    return dict({"id": "t%d" % i, "messages": [{"role": "user", "content": "timer %d" % i}],
                 "tools": TIMER, "call": {"name": "timer", "arguments": {"minutes": i}}}, **more)


def ended(pid):
    if not WINDOWS:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False
    import ctypes
    windows = ctypes.WinDLL("kernel32")
    windows.OpenProcess.restype = ctypes.c_void_p
    handle = windows.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE: wait for its end
    if not handle:
        return True
    try:
        return windows.WaitForSingleObject(ctypes.c_void_p(handle), 5000) == 0
    finally:
        windows.CloseHandle(ctypes.c_void_p(handle))


class TemplateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.server = self.dir / "llama-server"
        self.server.write_text(SERVER.replace(sys.executable, "python", 1) if WINDOWS else SERVER,
                               encoding="utf-8")
        self.server.chmod(0o755)
        if WINDOWS:  # it starts programs, not scripts: make one around the script, as pip does
            from pip._vendor.distlib.scripts import ScriptMaker
            made = self.dir / "bin"
            made.mkdir()
            maker = ScriptMaker(str(self.dir), str(made))
            maker.executable, maker.variants = sys.executable, {""}
            maker.make("llama-server")
            self.server = made / "llama-server.exe"
        self.log = self.dir / "log"
        env = mock.patch.dict(os.environ, {"FAKE_LOG": str(self.log), "PYTHONPATH": ROOT,
                                           "LLAMA_ARG_CHAT_TEMPLATE": "chatml"})
        env.start()
        self.addCleanup(env.stop)

    def compare(self, embedded, other, items, *flags):
        model, jinja, rows = self.dir / "m.gguf", self.dir / "o.jinja", self.dir / "e.jsonl"
        model.write_bytes(embedded if isinstance(embedded, bytes)
                          else gguf({"tokenizer.chat_template": embedded}))
        jinja.write_text(other, encoding="utf-8")
        rows.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
        return call("template", str(model), "--against", str(jinja), "--eval", str(rows),
                    "--llama-server", str(self.server), *flags)

    def logged(self):
        return [json.loads(l) for l in self.log.read_text().splitlines()]

    def test_same_prompts_stop_without_scoring(self):
        text = {"id": "a", "messages": [{"role": "user", "content": "hi"}], "answer": "Paris"}
        code, out, err = self.compare("x SAME", "x ", [text])
        self.assertEqual(code, 0, err)
        self.assertIn("The prompts match", out)
        self.assertEqual([r for r in self.logged() if r["asked"]], [])

    def test_doubled_braces_are_shown_and_scored(self):
        code, out, err = self.compare('call {{"name"}}', 'call {"name"}',
                                      [tool_item(i) for i in range(8)], "--json")
        self.assertEqual(code, 1, err)
        r = json.loads(out)
        self.assertEqual(r["first_difference"]["lines"][1:],
                         ['-call {{"name"}}', '+call {"name"}'])
        self.assertEqual((r["prompts_differ"], r["score_embedded"], r["score_other"]), (8, 0, 1))
        self.assertEqual((r["better_in_embedded"], r["better_in_other"]), (0, 8))
        self.assertAlmostEqual(r["p"], 2 / 2 ** 8)
        self.assertEqual(len(r["changed"]), 8)

    def test_text_report_and_a_gap_inside_the_noise(self):
        code, out, _ = self.compare("{{ CUT", "ok", [
            {"id": "a", "messages": [{"role": "user", "content": "capital?"}], "answer": "Paris"}])
        self.assertEqual(code, 0)
        for text in ("Right: embedded 0, other 1 of 1", "No difference in score beyond the noise",
                     "Cut off before the end: embedded 1, other 0. Raise --max-tokens (2048)", '- "{{ CUT"'):
            self.assertIn(text, out)

    def test_refused_items_count_as_wrong_and_shared_refusals_are_told(self):
        yes = {"id": "y", "messages": [{"role": "user", "content": "say"}], "answer": "Paris"}
        no = {"id": "n", "messages": [{"role": "user", "content": "no"}], "answer": "Paris"}
        r = json.loads(self.compare("REFUSE", "REFUSE ", [yes, no], "--json")[1])
        self.assertEqual((r["refused_embedded"], r["refused_other"], r["prompts_differ"]), (1, 1, 1))
        code, out, _ = self.compare("REFUSE", "REFUSE SAME", [yes, no])
        self.assertIn("The embedded template refuses 1 of the 2 items.", out)
        code, _, err = self.compare("REFUSE", "REFUSE SAME", [no])
        self.assertEqual(code, 2)
        self.assertIn("both templates refuse every item", err)
        r = json.loads(self.compare("REFUSE", "ok", [no], "--json")[1])
        self.assertEqual(r["first_difference"]["embedded_refusal"], "refused!")
        self.assertEqual((r["score_embedded"], r["score_other"]), (0, 1))

    def test_only_items_with_another_prompt_are_asked_twice(self):
        items = [{"id": w, "messages": [{"role": "user", "content": w}], "answer": "Paris"}
                 for w in ("no", "yes")]
        # One prompt is the same from both servers, the other holds the server's own name.
        with mock.patch.object(template.LlamaServer, "prompt", autospec=True,
                               side_effect=lambda s, i: ("p" if i["id"] == "yes" else
                                                         s.name, None)):
            self.compare("a", "b", items)
        self.assertEqual([r["asked"] for r in self.logged() if r["asked"]], ["no", "yes", "no"])

    def test_no_server_is_left_and_llama_settings_are_not_passed_on(self):
        self.compare("a", "b", [tool_item(1)])
        starts = [r for r in self.logged() if "pid" in r]
        self.assertEqual(len(starts), 3)
        for r in starts:
            self.assertEqual(r["env"], [])
            with self.assertRaises(ProcessLookupError):
                os.kill(r["pid"], 0)

    def test_a_server_that_stops_is_reported_with_its_words(self):
        code, out, err = self.compare("a", "BROKEN", [tool_item(1)])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("error: bad template", err)

    def test_the_same_prompt_can_still_read_tool_calls_differently(self):
        items = [tool_item(i) for i in range(8)]
        code, out, err = self.compare("x ", "x NOPARSE", items)
        self.assertEqual(code, 1, err)
        self.assertIn("The prompts match", out)
        self.assertIn("Right: embedded 8, other 0 of 8", out)

    def test_the_same_template_runs_nothing(self):
        code, out, _ = self.compare("x\n", "x", [tool_item(1)])
        self.assertEqual(code, 0)
        self.assertIn("Nothing was run", out)
        self.assertFalse(self.log.exists())

    def test_a_gguf_without_a_template_is_refused(self):
        code, _, err = self.compare(gguf({}), "x", [tool_item(1)])
        self.assertEqual(code, 2)
        self.assertIn("holds no chat template", err)

    def test_one_failed_answer_does_not_lose_the_others(self):
        code, out, _ = self.compare("a FAIL", "b", [tool_item(i) for i in range(1, 4)], "--json")
        r = json.loads(out)
        self.assertEqual((code, r["failed_embedded"], r["failed_other"]), (0, 1, 0))
        self.assertEqual(r["better_in_other"], 1)
        code, _, err = self.compare("a FAIL", "b FAIL", [tool_item(2)])
        self.assertEqual(code, 2)
        self.assertIn("answered no item", err)

    def test_an_item_too_long_is_refused_before_any_is_asked(self):
        long = tool_item(1)
        long["messages"][0]["content"] = "x" * 300
        code, _, err = self.compare("a", "b", [tool_item(2), long], "--ctx-size", "256")
        self.assertEqual(code, 2)
        self.assertIn("item t1: its prompt has 302 tokens and the context 256", err)
        self.assertEqual([r for r in self.logged() if r["asked"]], [])

    def test_a_proxy_is_not_used(self):
        with mock.patch.dict(os.environ, {"http_proxy": "http://127.0.0.1:1", "no_proxy": ""}):
            self.assertEqual(self.compare("a", "b", [tool_item(1)])[0], 0)

    def test_a_long_line_shows_its_difference(self):
        shown = template._shown(["-" + "x" * 500 + "one", "+" + "x" * 500 + "two"])
        self.assertIn("one", shown[0])
        self.assertIn("two", shown[1])
        # An extra line on one side does not pair the long lines wrongly.
        shown = template._shown(template._diff("date\n" + "x" * 500 + "one", "x" * 500 + "two"))
        self.assertEqual(len(shown), 3)
        self.assertIn("one", shown[1])
        self.assertIn("two", shown[2])

    def test_an_ignored_hangup_stays_ignored(self):
        before = signal.signal(HANGUP, signal.SIG_IGN)
        self.addCleanup(signal.signal, HANGUP, before)
        with template._ending_cleanly():
            self.assertEqual(signal.getsignal(HANGUP), signal.SIG_IGN)
            self.assertNotEqual(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)
        self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)

    def test_told_to_stop_it_stops_the_server_and_cleans_up(self):
        self.compare("a", "a", [tool_item(1)])  # writes the files
        (self.dir / "o.jinja").write_text("SLOW")
        temporary = self.dir / "temporary"
        temporary.mkdir()
        options = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {}
        run = subprocess.Popen(
            [sys.executable, "-m", "tune_verdict", "template", str(self.dir / "m.gguf"),
             "--against", str(self.dir / "o.jinja"), "--eval", str(self.dir / "e.jsonl"),
             "--llama-server", str(self.server)], cwd=ROOT, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, env=dict(os.environ, TMPDIR=str(temporary)), **options)
        self.addCleanup(run.kill)
        end = time.monotonic() + 30
        while time.monotonic() < end and not (self.log.exists() and any(
                r["asked"] for r in self.logged() if "pid" not in r)):
            if self.log.exists() and len([r for r in self.logged() if "pid" in r]) == 2:
                time.sleep(1)
                break
            time.sleep(0.1)
        # On Windows SIGTERM would end it at once; Ctrl-Break is what it can still act on.
        run.send_signal(signal.CTRL_BREAK_EVENT if WINDOWS else signal.SIGTERM)
        self.assertEqual(run.wait(20), 128 + (HANGUP if WINDOWS else signal.SIGTERM))
        for r in self.logged():
            if "pid" in r:
                self.assertTrue(ended(r["pid"]))
        self.assertEqual(list(temporary.iterdir()), [])

    @unittest.skipUnless(WINDOWS, "only Windows looks in the current folder")
    def test_a_program_in_the_current_folder_is_not_started(self):
        here = os.getcwd()
        self.addCleanup(os.chdir, here)
        os.chdir(self.server.parent)
        self.assertIsNone(template._on_path("llama-server"))
        with mock.patch.dict(os.environ, {"PATH": str(self.server.parent)}):
            self.assertEqual(template._on_path("llama-server"), str(self.server))

    def test_gguf_metadata(self):
        path = self.dir / "m.gguf"
        key = "tokenizer.chat_template"
        path.write_bytes(gguf({key: "D", key + ".tool_use": "T"}))
        self.assertEqual(template.gguf_templates(path), {"default": "D", "tool_use": "T"})
        whole = path.read_bytes()
        for bad in (whole[:-1], whole[:30], b"GGUF", b"x", gguf({}, version=1)):
            path.write_bytes(bad)
            with self.assertRaisesRegex(template.TemplateError, "not a GGUF file"):
                template.gguf_templates(path)

    def test_refused_input(self):
        prompt = {"id": "p", "prompt": "x", "answer": "y"}
        self.assertIn("no chat template touches", self.compare("a", "b", [prompt])[2])
        self.assertIn("no chat template found", self.compare("a", " ", [tool_item(1)])[2])
        self.assertIn("not found", self.compare("a", "b", [tool_item(1)], "--llama-server",
                                                str(self.dir / "none"))[2])
        code, _, err = call("template", str(self.dir / "o.jinja"), "--against", "x", "--eval",
                            str(self.dir / "e.jsonl"))
        self.assertEqual(code, 2)
        self.assertIn("not a GGUF file", err)

    def test_template_from_a_model_folder(self):
        folder = self.dir / "model"
        folder.mkdir()
        config = folder / "tokenizer_config.json"
        config.write_text(json.dumps({"chat_template": [
            {"name": "tool_use", "template": "T"}, {"name": "default", "template": "D"}]}))
        both = template.read_templates(folder)
        self.assertEqual(both, {"tool_use": "T", "default": "D"})
        text = {"id": "a", "messages": []}
        self.assertEqual(template.choose(both, [text], "x"), "D")
        self.assertEqual(template.choose(both, [tool_item(1)], "x"), "T")
        with self.assertRaisesRegex(template.TemplateError, "separate eval files"):
            template.choose(both, [text, tool_item(1)], "x")
        config.write_text(json.dumps({"chat_template": "C"}))
        self.assertEqual(template.read_templates(folder), {"default": "C"})
        (folder / "chat_template.jinja").write_text("J")
        self.assertEqual(template.read_templates(folder), {"default": "J"})
        named = folder / "additional_chat_templates"
        named.mkdir()
        (named / "tool_use.jinja").write_text("T")
        self.assertEqual(template.read_templates(folder), {"default": "J", "tool_use": "T"})
        config.write_text(json.dumps({"chat_template": [{"name": ["x"], "template": "T"}]}))
        with self.assertRaisesRegex(template.TemplateError, "no chat template found"):
            template.read_templates(config)
        config.write_text("[")
        with self.assertRaisesRegex(template.TemplateError, "not UTF-8 text holding JSON"):
            template.read_templates(config)


class ToolItemsTest(unittest.TestCase):
    def load(self, item, tools=True):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "e.jsonl"
            path.write_text(json.dumps(item), encoding="utf-8")
            return evalset.load(path, tools=tools)

    def test_checks(self):
        self.assertEqual(self.load(tool_item(1))[0]["call"]["name"], "timer")
        for more, reason in (({"answer": "x"}, "exactly one of \"answer\" and \"call\""),
                             ({"call": {"name": "other", "arguments": {}}}, "names no tool"),
                             ({"call": {"name": "timer", "arguments": "{}"}}, "\"call\" must be"),
                             ({"tools": []}, "\"tools\" must be"),
                             ({"tools": ["x"]}, "\"tools\" must be")):
            with self.assertRaisesRegex(evalset.EvalError, reason):
                self.load(tool_item(1, **more))
        with self.assertRaisesRegex(evalset.EvalError, "for tune-verdict template"):
            self.load(tool_item(1), tools=False)

    def test_a_call_is_right_only_when_it_is_the_one_expected(self):
        want = {"name": "timer", "arguments": {"minutes": 5}}

        def made(arguments, name="timer"):
            return {"name": name, "arguments": arguments}
        good = made('{"minutes": 5.0}')
        self.assertEqual(evalset.score_call([good], want), 1)
        for calls in ([], [good, good], [made('{"minutes": 5}', "other")], [made('{"minutes": "5"}')],
                      [made('{"minutes": 5, "x": 1}')], [made("{")], [made(None)]):
            self.assertEqual(evalset.score_call(calls, want), 0, calls)


@unittest.skipUnless(all(LIVE), "needs TUNE_VERDICT_LLAMA_GGUF and TUNE_VERDICT_LLAMA_TEMPLATE")
class LiveTest(unittest.TestCase):
    def test_a_real_server_builds_the_prompts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "e.jsonl"
            path.write_text(json.dumps(tool_item(5)), encoding="utf-8")
            r = template.compare(LIVE[0], LIVE[1], path, max_tokens=200)
        self.assertEqual(r["prompts_differ"], 1)
        self.assertIn('-{{"name"', r["first_difference"]["lines"][1])


if __name__ == "__main__":
    unittest.main()
