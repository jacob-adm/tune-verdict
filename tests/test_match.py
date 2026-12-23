# SPDX-License-Identifier: Apache-2.0
"""--match json: how an output's JSON value is read and compared, and the answers it refuses
before any training."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    from fixtures import ROOT, call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call
from tune_verdict import evalset, mcp

DATES = os.path.join(ROOT, "tests", "data", "dates")
ANSWER = json.dumps({"year": 2014, "month": 3, "day": 16, "tags": ["a", "b"]})


def right(output, answer=ANSWER):
    return evalset.score(output, answer, "json")


class JsonScoreTest(unittest.TestCase):

    def test_spacing_key_order_and_fences_do_not_matter(self):
        for output in ('{"year": 2014, "month": 3, "day": 16, "tags": ["a", "b"]}',
                       '{"tags":["a","b"],"day":16,"month":3,"year":2014}',
                       '```json\n{"day": 16, "month": 3,\n "year": 2014, "tags": ["a", "b"]}\n```',
                       '```\n{"year":2014,"month":3,"day":16,"tags":["a","b"]}\n```\nDone.',
                       'Here it is: {"year": 2014, "month": 3, "day": 16, "tags": ["a", "b"]} ok',
                       '{"year": 2014.0, "month": 3, "day": 16, "tags": ["a", "b"]}'):
            with self.subTest(output):
                self.assertEqual(right(output), 1)

    def test_other_values_types_and_no_json_are_wrong(self):
        for output in ('{"year": 2014, "month": 3, "day": 17, "tags": ["a", "b"]}',
                       '{"year": 2014, "month": 3, "day": 16, "tags": ["b", "a"]}',
                       '{"year": 2014, "month": 3, "day": 16, "tags": ["a", "b"], "x": 1}',
                       '{"year": "2014", "month": 3, "day": 16, "tags": ["a", "b"]}',
                       '{"year": 2014, "month": 3, "day": 16',
                       '2014-03-16', ''):
            with self.subTest(output):
                self.assertEqual(right(output), 0)

    def test_true_false_and_null_equal_only_themselves(self):
        self.assertEqual(right('{"ok": true}', '{"ok": true}'), 1)
        self.assertEqual(right('{"ok": 1}', '{"ok": true}'), 0)
        self.assertEqual(right('{"ok": 0}', '{"ok": false}'), 0)
        self.assertEqual(right('{"ok": 0}', '{"ok": null}'), 0)
        self.assertEqual(right('{"ok": null}', '{"ok": null}'), 1)

    def test_a_scalar_answer_is_the_whole_output_or_block(self):
        self.assertEqual(right("42", "42"), 1)
        self.assertEqual(right("```\n42\n```", "42"), 1)
        self.assertEqual(right("The answer is 42", "42"), 0)
        self.assertEqual(right('"Paris"', '"Paris"'), 1)
        self.assertEqual(right("Paris", '"Paris"'), 0)


class RefusedBeforeTrainingTest(unittest.TestCase):

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="tune-verdict-match-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.eval = self.dir / "eval.jsonl"
        self.eval.write_text('{"id": "ok", "prompt": "p", "answer": "{\\"v\\": 1}"}\n'
                             '{"id": "bad-1", "prompt": "p", "answer": "2014-03-16"}\n')
        self.said = "%s: item bad-1: with --match json the answer must be JSON text" % self.eval

    def test_run_and_sweep(self):
        for argv in (("run", "--model", "m", "--base", "--eval", str(self.eval), "--out",
                      str(self.dir / "run"), "--match", "json"),
                     ("sweep", "--model", "m", "--data", DATES, "--eval", str(self.eval),
                      "--out", str(self.dir / "sweep"), "--match", "json", "--rank", "4,8")):
            with self.subTest(argv[0]):
                code, _, err = call(*argv)
                self.assertEqual(code, 2)
                self.assertIn(self.said, err)
                self.assertEqual(sorted(os.listdir(self.dir)), ["eval.jsonl"])

    def test_the_same_answers_pass_with_exact(self):
        evalset.check(evalset.load(self.eval), "exact", self.eval)

    def test_mcp_start_sweep(self):
        server = mcp.Server()
        result = mcp.handle(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "start_sweep", "arguments": {
                "model": "m", "data": DATES, "eval": str(self.eval),
                "out": str(self.dir / "sweep"), "match": "json"},
            "_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
                      "io.modelcontextprotocol/clientCapabilities": {}}}})["result"]
        self.assertTrue(result["isError"])
        self.assertIn(self.said, result["content"][0]["text"])
        self.assertEqual(server.sweeps, {})

    def test_export_of_a_json_run(self):
        run = self.dir / "r4"
        (run / "adapter").mkdir(parents=True)
        (run / "job.json").write_text(json.dumps({"model": "m", "engine": "mlx", "train": True,
                                                  "knobs": {"fine_tune_type": "lora"}}))
        (run / "run.json").write_text(json.dumps({"run": "r4", "match": "json",
                                                  "scores": {"ok": 1, "bad-1": 0}}))
        code, _, err = call("export", str(run), "--eval", str(self.eval), "--out",
                            str(self.dir / "out"))
        self.assertEqual(code, 2)
        self.assertIn(self.said, err)
        self.assertFalse((self.dir / "out").exists())


if __name__ == "__main__":
    unittest.main()
