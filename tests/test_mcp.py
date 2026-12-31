# SPDX-License-Identifier: Apache-2.0
"""The MCP server: both protocol eras, each tool, refusals, a real stdio process, live sweeps."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock

try:
    from fixtures import ROOT, call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call
from tune_verdict import board, engine, mcp

STUDY = os.path.join(ROOT, "tests", "data", "study")
SWEEP = os.path.join(ROOT, "tests", "data", "sweep")
DATES = os.path.join(ROOT, "tests", "data", "dates")
EVAL = os.path.join(DATES, "eval.jsonl")
MODERN = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
          "io.modelcontextprotocol/clientCapabilities": {}}


def request(server, method, params=None, modern=True, mid=1):
    params = dict(params or {})
    if modern:
        params["_meta"] = MODERN
    return mcp.handle(server, {"jsonrpc": "2.0", "id": mid, "method": method, "params": params})


def tool(server, name, arguments, modern=True):
    reply = request(server, "tools/call", {"name": name, "arguments": arguments}, modern)
    return reply["result"]


def assert_all_ended(test, server, out):
    process = server.sweeps[os.path.realpath(out)]["process"]
    if os.name == "nt":
        from tune_verdict import windows
        test.assertEqual(windows.running(process), 0)
    else:
        with test.assertRaises(ProcessLookupError):
            os.killpg(process.pid, 0)


def study_files():
    return sorted(os.path.join(STUDY, f) for f in os.listdir(STUDY)
                  if f.endswith(".json") and f != "base.json")


class Scratch(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="tune-verdict-mcp-")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.server = mcp.Server()


class EncodingTest(Scratch):

    def test_a_byte_that_is_not_utf8_ends_only_its_own_message(self):
        ping = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping",
                           "params": {"_meta": MODERN}}).encode()
        for locale in ("C", "C.UTF-8", "en_US.UTF-8"):
            run = subprocess.run([sys.executable, "-m", "tune_verdict", "mcp"], cwd=ROOT,
                                 input=b'{"id": 1, "x": "\xff"}\n' + ping + b"\n",
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 env=dict(os.environ, LC_ALL=locale))
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout.splitlines()[-1])["id"], 7)

    def test_the_log_of_a_failed_process_keeps_its_letters(self):
        out = os.path.realpath(os.path.join(self.dir, "export"))
        missing = os.path.join(self.dir, "Jos\u00e9")
        with unittest.mock.patch.dict(os.environ, {"PYTHONIOENCODING": "cp1252"}):
            self.server._start(["export", "--json", "--eval=" + EVAL, "--out=" + out, "--",
                                missing], out, "export")
        self.server.sweeps[out]["process"].wait(60)
        found = tool(self.server, "export_status", {"out": out})["structuredContent"]
        self.assertIn("Jos\u00e9", "\n".join(found["process"]["log_tail"]))


class LegacyEraTest(unittest.TestCase):

    def test_initialize_echoes_a_supported_revision(self):
        for asked, answered in (("2025-06-18", "2025-06-18"), ("2025-11-25", "2025-11-25"),
                                ("2024-11-05", "2025-11-25"), (None, "2025-11-25")):
            server = mcp.Server()
            reply = request(server, "initialize", {"protocolVersion": asked}, modern=False)
            result = reply["result"]
            self.assertEqual(result["protocolVersion"], answered)
            self.assertEqual(result["capabilities"], {"tools": {}})
            self.assertEqual(result["serverInfo"]["name"], "tune-verdict")

    def test_legacy_wire_format_after_initialize(self):
        server = mcp.Server()
        request(server, "initialize", {"protocolVersion": "2025-06-18"}, modern=False)
        self.assertIsNone(mcp.handle(server, {"jsonrpc": "2.0",
                                              "method": "notifications/initialized"}))
        self.assertEqual(request(server, "ping", modern=False)["result"], {})
        listed = request(server, "tools/list", modern=False)["result"]
        self.assertEqual(set(listed), {"tools"})
        self.assertEqual([t["name"] for t in listed["tools"]],
                         ["verdict", "engines", "check_model", "plan", "start_sweep",
                          "sweep_status",
                          "stop_sweep", "start_export", "export_status"])
        called = tool(server, "engines", {}, modern=False)
        self.assertNotIn("resultType", called)
        self.assertFalse(called["isError"])


class ModernEraTest(unittest.TestCase):

    def setUp(self):
        self.server = mcp.Server()

    def test_discover(self):
        result = request(self.server, "server/discover")["result"]
        self.assertEqual(result["resultType"], "complete")
        self.assertEqual(result["supportedVersions"], ["2026-07-28"])
        self.assertEqual(result["capabilities"], {"tools": {}})
        self.assertEqual((result["cacheScope"], result["ttlMs"] > 0), ("public", True))
        info = result["_meta"]["io.modelcontextprotocol/serverInfo"]
        self.assertEqual(info["name"], "tune-verdict")

    def test_tools_list_and_call_carry_result_type(self):
        listed = request(self.server, "tools/list")["result"]
        self.assertEqual((listed["resultType"], listed["cacheScope"]), ("complete", "public"))
        for item in listed["tools"]:
            self.assertEqual(item["inputSchema"]["type"], "object")
            self.assertIn("readOnlyHint", item["annotations"])
        self.assertEqual(tool(self.server, "engines", {})["resultType"], "complete")

    def test_unsupported_version(self):
        reply = mcp.handle(self.server, {
            "jsonrpc": "2.0", "id": 7, "method": "tools/list", "params": {"_meta": {
                "io.modelcontextprotocol/protocolVersion": "2099-01-01",
                "io.modelcontextprotocol/clientCapabilities": {}}}})
        self.assertEqual(reply["id"], 7)
        self.assertEqual(reply["error"]["code"], -32022)
        self.assertEqual(reply["error"]["data"],
                         {"supported": ["2026-07-28"], "requested": "2099-01-01"})

    def test_malformed_requests(self):
        no_version = request(self.server, "tools/list", modern=False)
        self.assertEqual(no_version["error"]["code"], -32602)
        self.assertIn("io.modelcontextprotocol/protocolVersion", no_version["error"]["message"])
        no_caps = mcp.handle(self.server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list",
                                           "params": {"_meta": {
                                               "io.modelcontextprotocol/protocolVersion":
                                                   "2026-07-28"}}})
        self.assertEqual(no_caps["error"]["code"], -32602)
        self.assertEqual(request(self.server, "ping")["error"]["code"], -32601)
        self.assertEqual(request(self.server, "resources/list")["error"]["code"], -32601)
        self.assertEqual(request(self.server, "tools/call", {"name": "rm"})["error"]["code"],
                         -32602)
        self.assertEqual(request(self.server, "tools/list", {"cursor": "x"})["error"]["code"],
                         -32602)
        self.assertEqual(mcp.handle(self.server, [])["error"]["code"], -32600)
        self.assertIsNone(mcp.handle(self.server, {"jsonrpc": "2.0",
                                                   "method": "notifications/cancelled"}))

    def test_parse_error_and_one_line_per_reply(self):
        out = io.StringIO()
        lines = ['{"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": '
                 + json.dumps({"_meta": MODERN}) + "}", "{not json", "",
                 '{"jsonrpc": "2.0", "method": "notifications/initialized"}']
        mcp.serve(self.server, io.StringIO("\n".join(lines) + "\n"), out)
        replies = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(replies), 2)
        self.assertEqual(replies[1]["error"]["code"], -32700)


class StdioTest(unittest.TestCase):

    def test_a_real_process_answers_and_ends_at_end_of_input(self):
        messages = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize",
             "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                        "clientInfo": {"name": "test", "version": "0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                "name": "verdict", "arguments": {"runs": study_files(),
                                                 "base": os.path.join(STUDY, "base.json")}}},
        ]
        env = dict(os.environ, PYTHONPATH=ROOT)
        proc = subprocess.run([sys.executable, "-m", "tune_verdict", "mcp"], cwd=ROOT, env=env,
                              input="".join(json.dumps(m) + "\n" for m in messages),
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        replies = [json.loads(line) for line in proc.stdout.splitlines()]
        self.assertEqual([r["id"] for r in replies], [1, 2, 3])
        self.assertEqual(replies[0]["result"]["protocolVersion"], "2025-11-25")
        self.assertEqual(replies[2]["result"]["structuredContent"]["format"],
                         "tune-verdict-verdict/1")


class VerdictToolTest(Scratch):

    def test_same_object_as_the_command(self):
        base = os.path.join(STUDY, "base.json")
        code, stdout, _ = call("verdict", "--json", "--base", base, *study_files())
        result = tool(self.server, "verdict", {"runs": study_files(), "base": base})
        self.assertFalse(result["isError"])
        self.assertEqual(result["structuredContent"], json.loads(stdout))
        self.assertEqual(json.loads(result["content"][0]["text"]), json.loads(stdout))
        self.assertEqual(code, 1)

    def test_bad_input_is_a_tool_error(self):
        broken = os.path.join(self.dir, "broken.json")
        with open(broken, "w", encoding="utf-8") as handle:
            handle.write("{")
        for arguments, message in (
                ({"runs": [broken], "base": os.path.join(STUDY, "base.json")},
                 broken + ": not JSON"),
                ({"runs": study_files(), "alpha": 0.5}, "argument alpha: 0.0001 to 0.2"),
                ({"runs": []}, "argument runs"),
                ({"runs": study_files(), "colour": "red"}, "unknown argument: colour")):
            result = tool(self.server, "verdict", arguments)
            self.assertTrue(result["isError"], arguments)
            self.assertIn(message, result["content"][0]["text"])


class EnginesToolTest(Scratch):

    def test_installed_engines_and_auto(self):
        found = tool(self.server, "engines", {})["structuredContent"]
        rows = {row["name"]: row for row in found["engines"]}
        self.assertEqual(set(rows), {"mlx", "torch"})
        for name, row in rows.items():
            self.assertEqual(row["installed"], engine.available(name))
            self.assertIn("pip install 'tune-verdict[%s]'" % name, row["install"])
        self.assertEqual(rows["torch"]["refuses"], {"optimizer": ["muon"]})
        installed = [n for n in ("mlx", "torch") if rows[n]["installed"]]
        self.assertEqual(found["auto"], installed[0] if installed else None)


class StartSweepRefusalTest(Scratch):

    def start(self, **arguments):
        arguments = dict({"model": "model", "data": DATES, "eval": EVAL,
                          "out": os.path.join(self.dir, "sweep")}, **arguments)
        return tool(self.server, "start_sweep", arguments)

    def assertRefused(self, result, message):
        self.assertTrue(result["isError"])
        self.assertIn(message, result["content"][0]["text"])
        self.assertEqual(self.server.sweeps, {})
        self.assertFalse(os.path.exists(os.path.join(self.dir, "sweep")))

    def test_knob_values_are_checked_as_the_command_does(self):
        self.assertRefused(self.start(rank=[0]), "--rank must be 1 to 1024")
        self.assertRefused(self.start(rank=[4, 4]), "--rank: 4 is given twice")
        self.assertRefused(self.start(rank=["4"]), "argument rank: integer values are required")
        self.assertRefused(self.start(rank=4), "a non-empty list of values is required")
        self.assertRefused(self.start(optimizer=["lion"]), "--optimizer must be one of")
        self.assertRefused(self.start(engine="cuda"), "invalid choice: 'cuda'")
        self.assertRefused(self.start(alpha=0.9), "--alpha must be 0.0001 to 0.2")
        self.assertRefused(self.start(mask_prompt="yes"), "argument mask_prompt: true or false")
        self.assertRefused(self.start(model="a\nb"), "must not contain a line break")
        self.assertRefused(self.start(rank=list(range(1, 66))), "64")

    def test_values_that_look_like_flags_stay_values(self):
        argv, parsed = self.server.argv({"model": "--base", "data": DATES, "eval": EVAL,
                                         "out": "--json", "learning_rate": [1e-05, 0.0003]})
        self.assertIn("--model=--base", argv)
        self.assertEqual((parsed.model, parsed.out), ("--base", "--json"))
        self.assertEqual(parsed.learning_rate, [1e-05, 0.0003])

    def test_input_the_sweep_refuses(self):
        self.assertRefused(self.start(data=self.dir), "no train.jsonl")
        os.mkdir(os.path.join(self.dir, "sweep"))
        with open(os.path.join(self.dir, "sweep", "keep.txt"), "w", encoding="utf-8") as handle:
            handle.write("mine")
        result = self.start()
        self.assertTrue(result["isError"])
        self.assertIn("not an empty folder", result["content"][0]["text"])
        self.assertEqual(os.listdir(os.path.join(self.dir, "sweep")), ["keep.txt"])
        self.assertEqual(self.server.sweeps, {})

    @unittest.skipIf(any(engine.available(n) for n in engine.ENGINES), "an engine is installed")
    def test_no_engine(self):
        self.assertRefused(self.start(), "no engine is installed")

    @unittest.skipUnless(engine.available("torch"), "needs the torch engine")
    def test_muon_on_torch(self):
        self.assertRefused(self.start(engine="torch", optimizer=["adam", "muon"]),
                           "--optimizer muon is not available with the torch engine")


class StatusToolTest(Scratch):

    def test_a_finished_sweep_folder(self):
        result = tool(self.server, "sweep_status", {"out": SWEEP})
        found = result["structuredContent"]
        expected = board.state(SWEEP)
        self.assertEqual((found["verdict"], found["finished"]), (expected["verdict"], True))
        self.assertIsNone(found["process"])
        for row, full in zip(found["runs"], expected["runs"]):
            self.assertNotIn("train", row)
            self.assertEqual(row["last_val"], full["val"][-1] if full["val"] else None)
            self.assertEqual(row["status"], full["status"])
        with_losses = tool(self.server, "sweep_status", {"out": SWEEP, "losses": True})
        self.assertEqual(with_losses["structuredContent"]["runs"][1]["val"],
                         expected["runs"][1]["val"])

    def test_refusals(self):
        missing = tool(self.server, "sweep_status", {"out": os.path.join(self.dir, "none")})
        self.assertTrue(missing["isError"])
        self.assertIn("not a folder", missing["content"][0]["text"])
        stop = tool(self.server, "stop_sweep", {"out": SWEEP})
        self.assertTrue(stop["isError"])
        self.assertIn("not a sweep or export this server started", stop["content"][0]["text"])
        self.assertTrue(os.path.isfile(os.path.join(SWEEP, "sweep.json")))


LIVE = [(name, os.environ.get(env)) for name, env in
        (("mlx", "TUNE_VERDICT_MLX_MODEL"), ("torch", "TUNE_VERDICT_TORCH_MODEL"))
        if os.environ.get(env) and engine.available(name)]


@unittest.skipUnless(LIVE, "needs an engine and TUNE_VERDICT_MLX_MODEL or "
                           "TUNE_VERDICT_TORCH_MODEL")
class LiveSweepTest(Scratch):

    def start(self, out, **arguments):
        name, model = LIVE[0]
        arguments = dict({"model": model, "data": DATES, "eval": EVAL, "out": out,
                          "engine": name, "mask_prompt": True, "max_tokens": 16}, **arguments)
        result = tool(self.server, "start_sweep", arguments)
        self.assertFalse(result["isError"], result["content"][0]["text"])
        return result["structuredContent"]

    def status(self, out):
        return tool(self.server, "sweep_status", {"out": out})["structuredContent"]

    def test_start_and_follow_to_the_verdict(self):
        out = os.path.join(self.dir, "sweep")
        started = self.start(out, rank=[4], learning_rate=[1e-3], iters=[10],
                             steps_per_eval=5)
        self.assertEqual(started["runs"], ["base", "r4-a8-lr0.001-i10"])
        seen = set()
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            found = self.status(out)
            seen.update(row["status"] for row in found["runs"])
            if not found["process"]["running"]:
                break
            time.sleep(2)
        found = self.status(out)
        self.assertFalse(found["process"]["running"])
        self.assertIn(found["process"]["exit_code"], (0, 1))
        self.assertTrue(found["finished"] and found["final"])
        with open(os.path.join(out, "sweep.json"), encoding="utf-8") as handle:
            self.assertEqual(found["verdict"], json.load(handle)["verdict"])
        self.assertIn("training", seen)

    def test_stop_keeps_the_folder(self):
        out = os.path.join(self.dir, "long")
        started = self.start(out, iters=[100000], steps_per_eval=100000)
        training = os.path.join(out, started["runs"][1])
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline and not os.path.isdir(training):
            time.sleep(1)
        self.assertEqual(self.status(out)["runs"][1]["status"], "training")
        stopped = tool(self.server, "stop_sweep", {"out": out})["structuredContent"]
        self.assertEqual((stopped["process"]["running"], stopped["process"]["stopped"]),
                         (False, True))
        self.assertNotIn(stopped["process"]["exit_code"], (None, 0, 1))
        assert_all_ended(self, self.server, out)  # its training process ended too
        self.assertTrue(os.path.isfile(os.path.join(out, "base", "run.json")))
        found = self.status(out)
        self.assertFalse(found["finished"])
        again = tool(self.server, "stop_sweep", {"out": out})
        self.assertFalse(again["isError"])


if __name__ == "__main__":
    unittest.main()


def eval_ids():
    with open(EVAL, encoding="utf-8") as handle:
        return [json.loads(line)["id"] for line in handle if line.strip()]


class ExportToolTest(Scratch):
    """start_export and export_status on hand-made folders; no model is loaded."""

    def sweep(self, recommended="r4", engine_name="mlx", model="a-model"):
        root = os.path.join(self.dir, "sweep")
        run = os.path.join(root, "r4")
        os.makedirs(os.path.join(run, "adapter"))
        with open(os.path.join(run, "job.json"), "w", encoding="utf-8") as handle:
            json.dump({"model": model, "engine": engine_name, "train": True, "max_tokens": 16,
                       "knobs": {"fine_tune_type": "lora"}}, handle)
        with open(os.path.join(run, "run.json"), "w", encoding="utf-8") as handle:
            json.dump({"run": "r4", "match": "exact", "scores": {i: 1 for i in eval_ids()}},
                      handle)
        with open(os.path.join(root, "sweep.json"), "w", encoding="utf-8") as handle:
            json.dump({"base": "base", "verdict": {"recommended": recommended}}, handle)
        return root

    def start(self, folder, **arguments):
        return tool(self.server, "start_export",
                    dict({"folder": folder, "eval": EVAL,
                          "out": os.path.join(self.dir, "export")}, **arguments))

    def assertRefused(self, result, message, out=None):
        self.assertTrue(result["isError"])
        self.assertIn(message, result["content"][0]["text"])
        self.assertEqual(self.server.sweeps, {})
        if out is None:
            self.assertFalse(os.path.exists(os.path.join(self.dir, "export")))

    def test_refused_input_starts_nothing_and_writes_nothing(self):
        self.assertRefused(self.start(self.sweep(recommended="base")), "the untuned model")
        shutil.rmtree(os.path.join(self.dir, "sweep"))
        folder = self.sweep()
        other = os.path.join(self.dir, "other.jsonl")
        with open(other, "w", encoding="utf-8") as handle:
            handle.write('{"id": "x", "prompt": "p", "answer": "a"}\n')
        self.assertRefused(self.start(folder, eval=other), "its item ids are not the")
        self.assertRefused(self.start("-x"), "not a finished run folder")
        self.assertRefused(self.start(folder, dequantize="yes"), "dequantize")
        full = os.path.join(self.dir, "full")
        os.makedirs(full)
        open(os.path.join(full, "kept"), "w").close()
        self.assertRefused(self.start(folder, out=full), "not an empty folder", out=full)
        self.assertEqual(os.listdir(full), ["kept"])

    @unittest.skipIf(engine.available("mlx") and engine.available("torch"),
                     "both engines are installed")
    def test_an_engine_that_is_not_installed(self):
        missing = "mlx" if not engine.available("mlx") else "torch"
        self.assertRefused(self.start(self.sweep(engine_name=missing)),
                           "the %s engine needs" % missing)

    def test_a_finished_export_folder_is_read(self):
        out = os.path.join(self.dir, "done")
        os.makedirs(out)
        result = {"format": "tune-verdict-export/1", "run": "r4", "differs": False}
        with open(os.path.join(out, "export.json"), "w", encoding="utf-8") as handle:
            json.dump(result, handle)
        found = tool(self.server, "export_status", {"out": out})["structuredContent"]
        self.assertEqual((found["stage"], found["result"], found["process"]),
                         ("done", result, None))

    def test_a_folder_with_no_export(self):
        found = tool(self.server, "export_status", {"out": self.dir})
        self.assertTrue(found["isError"])
        self.assertIn("no export.json in it", found["content"][0]["text"])

    @unittest.skipUnless(engine.available("mlx") or engine.available("torch"),
                         "needs an engine installed")
    def test_a_failed_export_reports_its_log(self):
        name = "mlx" if engine.available("mlx") else "torch"
        missing = os.path.join(self.dir, "no-such-model")
        started = self.start(self.sweep(engine_name=name, model=missing))["structuredContent"]
        self.assertEqual((started["run"], started["engine"]), ("r4", name))
        deadline = time.monotonic() + 300
        found = None
        while time.monotonic() < deadline:
            found = tool(self.server, "export_status", {"out": started["out"]})
            found = found["structuredContent"]
            if not found["process"]["running"]:
                break
            time.sleep(0.5)
        self.assertEqual((found["stage"], found["result"], found["process"]["exit_code"]),
                         ("failed", None, 2))
        self.assertIn("fusing failed", "\n".join(found["process"]["log_tail"]))
        followed = tool(self.server, "sweep_status", {"out": started["out"]})
        self.assertTrue(followed["isError"])


    # export_status on real background processes this server started, with or without an engine
    # installed. start_export itself needs an engine; LiveExportToolTest covers it.
    def follow(self, out):
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            found = tool(self.server, "export_status", {"out": out})["structuredContent"]
            if not found["process"]["running"]:
                return found
            time.sleep(0.2)
        self.fail("the process did not end")

    def test_a_failed_export_process_is_reported(self):
        out = os.path.realpath(os.path.join(self.dir, "export"))
        folder = self.sweep(model=os.path.join(self.dir, "no-such-model"))
        self.server._start(["export", "--json", "--eval=" + EVAL, "--out=" + out, "--", folder],
                           out, "export")
        found = self.follow(out)
        self.assertEqual((found["stage"], found["result"], found["process"]["exit_code"]),
                         ("failed", None, 2))
        self.assertTrue(found["process"]["log_tail"][-1].startswith("tune-verdict: "),
                        found["process"]["log_tail"])

    def test_a_stopped_export_process_is_reported(self):
        # Stopping is the same for every process this server starts; a page server on a free
        # port runs until it is stopped, as a long export does.
        out = os.path.realpath(os.path.join(self.dir, "export"))
        self.server._start(["serve", "--port=0", SWEEP], out, "export")
        self.assertEqual(tool(self.server, "export_status", {"out": out})
                         ["structuredContent"]["stage"], "fusing")
        stopped = tool(self.server, "stop_sweep", {"out": out})["structuredContent"]
        self.assertEqual((stopped["process"]["running"], stopped["process"]["stopped"]),
                         (False, True))
        found = tool(self.server, "export_status", {"out": out})["structuredContent"]
        self.assertEqual((found["stage"], found["result"]), ("stopped", None))
        assert_all_ended(self, self.server, out)

    def test_stopping_ends_what_the_process_started_and_nothing_else(self):
        out = os.path.realpath(os.path.join(self.dir, "export"))
        started, late = os.path.join(self.dir, "started"), os.path.join(self.dir, "late")
        package = os.path.join(self.dir, "first", "tune_verdict")  # stands in for a long sweep
        os.makedirs(package)
        open(os.path.join(package, "__init__.py"), "w").close()
        child = "import time; open(%r, 'w').close(); time.sleep(5); open(%r, 'w').close()" % (
            started, late)
        with open(os.path.join(package, "__main__.py"), "w", encoding="utf-8") as handle:
            handle.write("import subprocess, sys\n"
                         "subprocess.run([sys.executable, '-c', %r])\n" % child)
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        here = os.getcwd()
        self.addCleanup(os.chdir, here)
        os.chdir(os.path.dirname(package))  # python -m looks in the current folder first
        self.server._start([], out, "export")
        os.chdir(here)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not os.path.exists(started):
            time.sleep(0.05)
        self.assertTrue(os.path.exists(started))
        stopped = tool(self.server, "stop_sweep", {"out": out})["structuredContent"]
        self.assertFalse(stopped["process"]["running"])
        assert_all_ended(self, self.server, out)
        time.sleep(5)
        self.assertFalse(os.path.exists(late))
        self.assertIsNone(other.poll())


class LiveExportToolTest(Scratch):

    def setUp(self):
        super().setUp()
        if not LIVE:
            self.skipTest("needs an engine and TUNE_VERDICT_MLX_MODEL or TUNE_VERDICT_TORCH_MODEL")
        name, model = LIVE[0]
        self.run_dir = os.path.join(self.dir, "run")
        engine.run(model, EVAL, self.run_dir, data=DATES, max_tokens=16, engine_name=name,
                   knobs={"iters": 10, "rank": 4, "batch_size": 4, "steps_per_eval": 10,
                          "mask_prompt": True})

    def start(self, out):
        result = tool(self.server, "start_export",
                      {"folder": self.run_dir, "eval": EVAL, "out": out})
        self.assertFalse(result["isError"], result["content"][0]["text"])
        return result["structuredContent"]

    def status(self, out):
        return tool(self.server, "export_status", {"out": out})["structuredContent"]

    def test_start_and_follow_to_the_result(self):
        out = os.path.join(self.dir, "export")
        started = self.start(out)
        self.assertEqual(started["run_folder"], os.path.realpath(self.run_dir))
        seen = set()
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            found = self.status(out)
            seen.add(found["stage"])
            if not found["process"]["running"]:
                break
            time.sleep(0.5)
        found = self.status(out)
        with open(os.path.join(out, "export.json"), encoding="utf-8") as handle:
            self.assertEqual(found["result"], json.load(handle))
        self.assertEqual(found["stage"], "done")
        self.assertEqual(found["process"]["exit_code"], 1 if found["result"]["differs"] else 0)
        self.assertTrue(seen & {"fusing", "scoring"}, seen)

    def test_stop_an_export(self):
        out = os.path.join(self.dir, "stopped")
        self.start(out)
        stopped = tool(self.server, "stop_sweep", {"out": out})["structuredContent"]
        self.assertEqual((stopped["process"]["running"], stopped["process"]["stopped"]),
                         (False, True))
        found = self.status(out)
        self.assertEqual((found["stage"], found["result"]), ("stopped", None))
