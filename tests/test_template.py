# SPDX-License-Identifier: Apache-2.0
"""tune-verdict template against a stand-in llama-server program: the prompts, the scoring of tool
calls, what is refused, and that no server is left running."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from fixtures import call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import call
from tune_verdict import evalset, template

LIVE = [os.environ.get("TUNE_VERDICT_LLAMA_" + n) for n in ("GGUF", "TEMPLATE")]

# The stand-in "renders" TEMPLATE + the last message. It calls the tool rightly only when the
# prompt has no doubled braces, and a template with REFUSE raises on a message with "no".
SERVER = '''#!%s
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
a = sys.argv
def arg(n, d=None): return a[a.index(n) + 1] if n in a else d
if "--chat-template-file" in a: t = open(arg("--chat-template-file")).read()
else: t = open(arg("--model"), "rb").read()[4:].decode()
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"pid": os.getpid(), "env": sorted(k for k in os.environ if k.startswith("LLAMA_")), "asked": None}) + "\\n")
if "BROKEN" in t: print("error: bad template"); sys.exit(3)
class H(BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def out(self, code, body):
        d = json.dumps(body).encode(); self.send_response(code)
        self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
    def do_GET(self):
        self.out(200, {"data": [{"id": arg("--alias")}]})
    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        said = b["messages"][-1]["content"]
        if "REFUSE" in t and "no" in said: return self.out(500, {"error": {"message": "refused!"}})
        if self.path == "/apply-template": return self.out(200, {"prompt": t.replace("SAME", "") + "\\n" + said})
        with open(os.environ["FAKE_LOG"], "a") as f: f.write(json.dumps({"asked": said}) + "\\n")
        if "tools" in b and "{{" not in t:
            m = {"content": None, "tool_calls": [{"function": {"name": "timer", "arguments": json.dumps({"minutes": int(said.split()[-1])})}}]}
        else: m = {"content": "Paris" if "{{" not in t else "I cannot."}
        self.out(200, {"choices": [{"message": m, "finish_reason": "length" if "CUT" in t else "stop"}]})
HTTPServer(("127.0.0.1", int(arg("--port"))), H).serve_forever()
''' % sys.executable

TIMER = [{"type": "function", "function": {"name": "timer", "parameters": {"type": "object"}}}]


def tool_item(i, **more):
    return dict({"id": "t%d" % i, "messages": [{"role": "user", "content": "timer %d" % i}],
                 "tools": TIMER, "call": {"name": "timer", "arguments": {"minutes": i}}}, **more)


class TemplateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.server = self.dir / "llama-server"
        self.server.write_text(SERVER, encoding="utf-8")
        self.server.chmod(0o755)
        self.log = self.dir / "log"
        env = mock.patch.dict(os.environ, {"FAKE_LOG": str(self.log),
                                           "LLAMA_ARG_CHAT_TEMPLATE": "chatml"})
        env.start()
        self.addCleanup(env.stop)

    def compare(self, embedded, other, items, *flags):
        gguf, jinja, rows = self.dir / "m.gguf", self.dir / "o.jinja", self.dir / "e.jsonl"
        gguf.write_bytes(b"GGUF" + embedded.encode())
        jinja.write_text(other, encoding="utf-8")
        rows.write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
        return call("template", str(gguf), "--against", str(jinja), "--eval", str(rows),
                    "--llama-server", str(self.server), *flags)

    def logged(self):
        return [json.loads(l) for l in self.log.read_text().splitlines()]

    def test_same_prompts_stop_without_scoring(self):
        code, out, err = self.compare("x SAME", "x ", [tool_item(1)])
        self.assertEqual(code, 0, err)
        self.assertIn("The prompts match", out)
        self.assertEqual([r for r in self.logged() if r["asked"]], [])

    def test_doubled_braces_are_shown_and_scored(self):
        code, out, err = self.compare('call {{"name"}}', 'call {"name"}',
                                      [tool_item(i) for i in range(8)], "--json")
        self.assertEqual(code, 1, err)
        r = json.loads(out)
        self.assertEqual(r["first_difference"]["lines"], ['-call {{"name"}}', '+call {"name"}'])
        self.assertEqual((r["prompts_differ"], r["score_embedded"], r["score_other"]), (8, 0, 1))
        self.assertEqual((r["better_in_embedded"], r["better_in_other"]), (0, 8))
        self.assertAlmostEqual(r["p"], 2 / 2 ** 8)
        self.assertEqual(len(r["changed"]), 8)

    def test_text_report_and_a_gap_inside_the_noise(self):
        code, out, _ = self.compare("{{ CUT", "ok", [
            {"id": "a", "messages": [{"role": "user", "content": "capital?"}], "answer": "Paris"}])
        self.assertEqual(code, 0)
        for text in ("Right: embedded 0, other 1 of 1", "No difference in score beyond the noise",
                     "Cut off at 2048 tokens: embedded 1, other 0", '- "{{ CUT"'):
            self.assertIn(text, out)

    def test_refused_items_count_as_wrong_and_shared_refusals_are_told(self):
        yes = {"id": "y", "messages": [{"role": "user", "content": "say"}], "answer": "Paris"}
        no = {"id": "n", "messages": [{"role": "user", "content": "no"}], "answer": "Paris"}
        r = json.loads(self.compare("REFUSE", "REFUSE ", [yes, no], "--json")[1])
        self.assertEqual((r["refused_embedded"], r["refused_other"], r["prompts_differ"]), (1, 1, 1))
        code, out, _ = self.compare("REFUSE", "REFUSE", [yes, no])
        self.assertIn("The embedded template refuses 1 of the 2 items.", out)
        code, _, err = self.compare("REFUSE", "REFUSE", [no])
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

    def test_refused_input(self):
        prompt = {"id": "p", "prompt": "x", "answer": "y"}
        self.assertIn("no chat template touches", self.compare("a", "b", [prompt])[2])
        self.assertIn("no chat template found", self.compare("a", " ", [tool_item(1)])[2])
        self.assertIn("not found", self.compare("a", "b", [tool_item(1)], "--llama-server",
                                                str(self.dir / "none"))[2])
        code, _, err = call("template", str(self.dir / "o.jinja"), "--against", "x", "--eval", "y")
        self.assertEqual(code, 2)
        self.assertIn("not a GGUF file", err)

    def test_template_from_a_model_folder(self):
        folder = self.dir / "model"
        folder.mkdir()
        config = folder / "tokenizer_config.json"
        config.write_text(json.dumps({"chat_template": [
            {"name": "tool_use", "template": "T"}, {"name": "default", "template": "D"}]}))
        self.assertEqual(template.read_template(folder), "D")
        config.write_text(json.dumps({"chat_template": "C"}))
        self.assertEqual(template.read_template(folder), "C")
        (folder / "chat_template.jinja").write_text("J")
        self.assertEqual(template.read_template(folder), "J")
        config.write_text("[")
        with self.assertRaisesRegex(template.TemplateError, "not UTF-8 text holding JSON"):
            template.read_template(config)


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
        self.assertIn('-{{"name"', r["first_difference"]["lines"][0])


if __name__ == "__main__":
    unittest.main()
