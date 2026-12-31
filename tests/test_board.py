# SPDX-License-Identifier: Apache-2.0
"""The verdict board: its state from real run folders, and its server, over a real socket."""
import http.client
import json
import os
import re
import shutil
import socket
import tempfile
import threading
import unittest

try:
    from fixtures import ROOT, call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call
from tune_verdict import board
from tune_verdict.verdict import decide, parse_run

# A real sweep (gemma-3-270m-it, MLX 8-bit, the date task): rank 4,8 x learning rate
# 1e-5,1e-4,1e-3 at alpha 80, batch 8, 60 iterations. Kept per run: job.json without its
# paths, events.jsonl and run.json with the model's folder name only; adapters and outputs left out.
SWEEP = os.path.join(ROOT, "tests", "data", "sweep")


def load(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as handle:
        return json.load(handle)


class Scratch(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="tune-verdict-board-")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def copy(self):
        target = os.path.join(self.dir, "sweep")
        shutil.copytree(SWEEP, target)
        return target


class FinishedSweepTest(unittest.TestCase):

    def test_state_of_a_finished_sweep(self):
        got = board.state(SWEEP)
        self.assertEqual((got["format"], got["finished"], got["final"]),
                         ("tune-verdict-board/1", True, True))
        self.assertEqual(got["verdict"], load(SWEEP, "sweep.json")["verdict"])
        runs = {r["folder"]: r for r in got["runs"]}
        self.assertEqual(got["runs"][0]["folder"], "base")
        self.assertTrue(runs["base"]["base"])
        listed = [r["folder"] for r in load(SWEEP, "sweep.json")["runs"]]
        self.assertEqual([r["folder"] for r in got["runs"][1:]], listed)
        for row in load(SWEEP, "sweep.json")["runs"]:
            run = runs[row["folder"]]
            self.assertEqual(run["status"], row["status"])
            self.assertTrue(run["val"])
            self.assertEqual(run["knobs"]["lora_alpha"], 80)
            if row["status"] == "stopped":
                self.assertEqual((run["iteration"], run["reason"]),
                                 (row["iteration"], row["reason"]))
            else:
                self.assertEqual(run["right"], round(row["score"] * run["items"]))
                self.assertEqual(run["val_loss"], row["val_loss"])
        self.assertIn("stopped", {r["status"] for r in got["runs"]})
        json.dumps(got, allow_nan=False)

    def test_page_never_parses_data_as_html(self):
        with open(os.path.join(ROOT, "tune_verdict", "web", "app.js"), encoding="utf-8") as handle:
            script = handle.read()
        for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(",
                     "new Function", "setAttribute(\"style\""):
            self.assertNotIn(sink, script)
        page = os.path.join(ROOT, "tune_verdict", "web", "index.html")
        with open(page, encoding="utf-8") as handle:
            page = handle.read()
        self.assertIsNone(re.search(r"<script>|\sstyle=|\son[a-z]+=", page))


class SettingsTest(Scratch):
    """The settings verdict on the board: in the state, and a page section hidden until then."""

    def test_state_of_runs_with_seeds_carries_the_settings(self):
        seeds = os.path.join(ROOT, "tests", "data", "seeds")
        folder = os.path.join(self.dir, "seeds")
        for name in sorted(os.listdir(seeds)):
            if name.endswith(".json") and name != "verdict-without-settings.json":
                os.makedirs(os.path.join(folder, name[:-5]))
                shutil.copy(os.path.join(seeds, name), os.path.join(folder, name[:-5], "run.json"))
        with open(os.path.join(folder, "base", "job.json"), "w", encoding="utf-8") as handle:
            json.dump({"train": False}, handle)  # how a run folder says it is the base
        got = board.state(folder)
        self.assertFalse(got["final"])
        self.assertEqual(len(got["verdict"]["settings"]["rows"]), 5)
        self.assertEqual(sum(len(t["runs"]) for t in got["verdict"]["settings"]["rows"]), 10)
        # A sweep.json from before settings has no such key; the page treats it as null.
        self.assertIsNone(board.state(self.copy())["verdict"].get("settings"))

    def test_stopped_runs_count_in_their_setting(self):
        seeds = os.path.join(ROOT, "tests", "data", "seeds")
        folder = os.path.join(self.dir, "seeds")
        for name in sorted(os.listdir(seeds)):
            if name.endswith(".json") and name != "verdict-without-settings.json":
                os.makedirs(os.path.join(folder, name[:-5]))
                shutil.copy(os.path.join(seeds, name), os.path.join(folder, name[:-5], "run.json"))
        with open(os.path.join(folder, "base", "job.json"), "w", encoding="utf-8") as handle:
            json.dump({"train": False}, handle)
        # A third seed the alarm stopped: job.json holds the knobs as given, without scale.
        knobs = dict(load(seeds, "r4-lr0.001-seed0.json")["knobs"], seed=2)
        del knobs["scale"]
        stopped = os.path.join(folder, "r4-lr0.001-seed2")
        os.makedirs(stopped)
        with open(os.path.join(stopped, "job.json"), "w", encoding="utf-8") as handle:
            json.dump({"train": True, "knobs": knobs}, handle)
        with open(os.path.join(stopped, "events.jsonl"), "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": "stopped", "iteration": 20, "reason": "blow-up"}) + "\n")
        got = board.state(folder)
        rows = {t["setting"]: t for t in got["verdict"]["settings"]["rows"]}
        row = rows["learning_rate=0.001 lora_alpha=8.0 rank=4"]
        self.assertEqual(row["stopped"], [{"run": "r4-lr0.001-seed2", "seed": 2}])
        self.assertEqual(row["runs"], ["r4-lr0.001-seed0", "r4-lr0.001-seed1"])
        self.assertAlmostEqual(row["score"], (0.645 + 0.0 + 0.0) / 3)
        self.assertEqual(len(rows), 5)

    def test_the_page_section_starts_hidden(self):
        with open(os.path.join(ROOT, "tune_verdict", "web", "index.html"), encoding="utf-8") as h:
            page = h.read()
        self.assertIn('<section id="settings-section" aria-labelledby="settings-h" hidden>', page)
        for column in ("Setting", "Seeds", "Mean", "Spread", "Against the best", "Cost",
                       "Against the base"):
            self.assertIn(">%s</th>" % column, page)
        with open(os.path.join(ROOT, "tune_verdict", "web", "app.js"), encoding="utf-8") as h:
            script = h.read()
        self.assertIn('$("settings-section").hidden = !s;', script)


class LiveSweepTest(Scratch):

    def test_state_while_a_sweep_trains(self):
        folder = self.copy()
        os.remove(os.path.join(folder, "sweep.json"))
        training = os.path.join(folder, "r8-lr0.0001")
        os.remove(os.path.join(training, "run.json"))
        got = board.state(folder)
        self.assertEqual((got["finished"], got["final"]), (False, False))
        runs = {r["folder"]: r for r in got["runs"]}
        self.assertEqual(runs["r8-lr0.0001"]["status"], "training")
        self.assertTrue(runs["r8-lr0.0001"]["val"])
        self.assertEqual(runs["r8-lr0.0001"]["knobs"]["rank"], 8)
        done = [parse_run(load(folder, r["folder"], "run.json"), r["folder"])
                for r in got["runs"] if r["status"] == "done" and not r["base"]]
        self.assertEqual(len(done), 3)
        expected = decide(done, base=parse_run(load(folder, "base", "run.json"), "base"))
        self.assertEqual(got["verdict"], expected)
        self.assertNotIn("r8-lr0.0001", [t["run"] for t in got["verdict"]["runs"]])

    def test_half_written_files_and_links_are_skipped(self):
        folder = self.copy()
        os.remove(os.path.join(folder, "sweep.json"))
        with open(os.path.join(folder, "r4-lr1e-05", "run.json"), "w", encoding="utf-8") as handle:
            handle.write('{"format": "tune-verdict-run/1", "run": "r4')
        events = os.path.join(folder, "r4-lr1e-05", "events.jsonl")
        with open(events, "a", encoding="utf-8") as handle:
            handle.write('{"event": "train", "iter')
        outside = os.path.join(self.dir, "outside")
        shutil.copytree(os.path.join(SWEEP, "r8-lr1e-05"), outside)
        try:
            os.symlink(outside, os.path.join(folder, "linked"))
        except OSError:
            if os.name != "nt":
                raise
            self.skipTest("this Windows account may not make links")
        runs = {r["folder"]: r for r in board.state(folder)["runs"]}
        self.assertEqual(runs["r4-lr1e-05"]["status"], "training")
        self.assertNotIn("linked", runs)


class ServerTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.server = board.make_server(SWEEP, 0)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def ask(self, path, method="GET", host=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.putrequest(method, path, skip_host=True)
        if host is not False:
            conn.putheader("Host", host or "127.0.0.1:%d" % self.port)
        conn.endheaders()
        response = conn.getresponse()
        body = response.read()
        conn.close()
        return response, body

    def test_listens_on_loopback_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_page_and_state(self):
        for path, kind in (("/", "text/html"), ("/app.js", "text/javascript"),
                           ("/style.css", "text/css"), ("/api/state", "application/json")):
            response, body = self.ask(path)
            self.assertEqual(response.status, 200, path)
            self.assertTrue(response.getheader("Content-Type").startswith(kind), path)
            policy = response.getheader("Content-Security-Policy")
            self.assertIn("default-src 'none'", policy)
            self.assertIn("script-src 'self'", policy)
            self.assertEqual(response.getheader("X-Content-Type-Options"), "nosniff")
        _, body = self.ask("/api/state")
        self.assertEqual(json.loads(body), board.state(SWEEP))
        response, body = self.ask("/", host="localhost:%d" % self.port)
        self.assertEqual(response.status, 200)
        response, body = self.ask("/", method="HEAD")
        self.assertEqual((response.status, body), (200, b""))

    def test_refusals(self):
        for host in ("evil.example:%d" % self.port, "127.0.0.1:1", "127.0.0.1", False):
            self.assertEqual(self.ask("/api/state", host=host)[0].status, 403, host)
        for path in ("/../pyproject.toml", "/web/app.js", "/tune_verdict/cli.py",
                     "/%2e%2e/pyproject.toml", "/api/state/../../README.md", "/api/runs/base",
                     "/base/run.json", "/sweep.json"):
            self.assertEqual(self.ask(path)[0].status, 404, path)
        for method in ("POST", "PUT", "DELETE", "PATCH", "OPTIONS"):
            response, _ = self.ask("/api/state", method=method)
            self.assertEqual(response.status, 405, method)
            self.assertEqual(response.getheader("Allow"), "GET, HEAD")


class RefusalTest(unittest.TestCase):

    def test_refused_before_start(self):
        empty = tempfile.mkdtemp(prefix="tune-verdict-empty-")
        self.addCleanup(shutil.rmtree, empty, True)
        code, out, err = call("serve", os.path.join(empty, "missing"))
        self.assertEqual((code, out), (2, ""))
        self.assertIn("not a folder", err)
        code, out, err = call("serve", empty)
        self.assertEqual((code, out), (2, ""))
        self.assertIn("no runs in it", err)
        taken = socket.socket()
        self.addCleanup(taken.close)
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        code, out, err = call("serve", SWEEP, "--port", str(taken.getsockname()[1]))
        self.assertEqual((code, out), (2, ""))
        self.assertIn("cannot listen on 127.0.0.1:%d" % taken.getsockname()[1], err)


if __name__ == "__main__":
    unittest.main()
