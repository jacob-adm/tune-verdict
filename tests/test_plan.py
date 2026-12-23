# SPDX-License-Identifier: Apache-2.0
"""tune-verdict plan: the exact power of the verdict's paired test before any training, the
smallest gain and the items a gain needs, and the same numbers as text, JSON and MCP."""
import contextlib
import io
import json
import os
import random
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    from fixtures import ROOT, call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call
from tune_verdict import mcp, plan, stats

EVAL = os.path.join(ROOT, "tests", "data", "dates", "eval.jsonl")
META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {}}


def simulate(n, changed, gain, alpha, draws, seed):
    """The share of DRAWS random pairs of runs in which the verdict's test names the better."""
    rng, found = random.Random(seed), 0
    for _ in range(draws):
        first = second = 0
        for _ in range(n):
            u = rng.random()
            if u < (changed + gain) / 2:
                second += 1
            elif u < changed:
                first += 1
        found += stats.mcnemar([1] * first + [0] * second,
                               [0] * first + [1] * second)[0] <= alpha and second > first
    return found / draws


def tool(server, name, arguments):
    return mcp.handle(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
        "name": name, "arguments": arguments, "_meta": META}})["result"]


class PowerTest(unittest.TestCase):

    def test_critical_counts_are_the_verdicts_test(self):
        for alpha in (0.05, 0.01, 0.05 / 7):
            exact = plan._Power(alpha)
            for k in range(0, 201):
                want = next((x for x in range(k // 2 + 1, k + 1)
                             if stats.mcnemar([1] * (k - x) + [0] * x,
                                              [0] * (k - x) + [1] * x)[0] <= alpha), None)
                self.assertEqual(exact.critical(k), want, (alpha, k))

    def test_power_matches_a_simulation(self):
        for n, changed, gain in ((400, 0.1, 0.05), (100, 0.1, 0.06), (300, 0.2, 0.04)):
            with self.subTest((n, changed, gain)):
                exact = plan._Power(0.05).power(n, changed, gain)
                self.assertAlmostEqual(exact, simulate(n, changed, gain, 0.05, 4000, n),
                                       delta=0.02)

    def test_six_one_way_items_are_the_floor(self):
        exact = plan._Power(0.05)
        self.assertEqual(exact.power(6, 1.0, 1.0), 1.0)
        self.assertEqual(exact.power(5, 1.0, 1.0), 0.0)
        self.assertIsNone(plan.smallest_gain(5, 1.0, 0.05, 0.8))
        self.assertIsNone(plan.smallest_gain(100, 0.05, 0.05, 0.8))  # 5 changed items expected

    def test_more_items_find_smaller_gains(self):
        gains = [plan.smallest_gain(n, 0.1, 0.05, 0.8) for n in (100, 400, 1600)]
        self.assertEqual(gains, sorted(gains, reverse=True))
        self.assertLess(gains[-1], gains[0] / 3)
        exact = plan._Power(0.05)
        powers = [exact.power(400, 0.1, g) for g in (0.01, 0.03, 0.05, 0.08)]
        self.assertEqual(powers, sorted(powers))

    def test_the_smallest_gain_is_the_first_to_reach_the_power(self):
        exact, found = plan._Power(0.05), plan.smallest_gain(400, 0.1, 0.05, 0.8)
        self.assertGreaterEqual(exact.power(400, 0.1, found), 0.8)
        self.assertLess(exact.power(400, 0.1, found - 0.001), 0.8)

    def test_items_for_a_gain(self):
        exact, needed = plan._Power(0.05), plan.items_for(0.03, 0.1, 0.05, 0.8)
        self.assertGreaterEqual(exact.power(needed, 0.1, 0.03), 0.8)
        self.assertLess(exact.power(needed - 1, 0.1, 0.03), 0.8)
        self.assertIsNone(plan.items_for(0.2, 0.1, 0.05, 0.8))
        self.assertIsNone(plan.items_for(0.0005, 0.05, 0.05, 0.8))  # more than 100,000

    def test_alpha_is_split_over_the_runs(self):
        one, eight = plan.plan(400), plan.plan(400, runs=8)
        self.assertEqual(eight["alpha_per_comparison"], 0.05 / 8)
        for a, b in zip(one["rows"], eight["rows"]):
            self.assertGreater(b["smallest_gain_points"], a["smallest_gain_points"])
        self.assertEqual((eight["fewest_one_way"], eight["fewest_seeds"]),
                         (stats.fewest_one_way(0.05 / 8), stats.fewest_seeds(0.05 / 8)))


class CommandTest(unittest.TestCase):

    def test_text_json_and_mcp_say_the_same(self):
        argv = ("plan", "--items", "400", "--gain", "3", "--changed", "2,10")
        code, text, _ = call(*argv)
        self.assertEqual(code, 0)
        code, out, _ = call(*argv, "--json")
        result = json.loads(out)
        self.assertEqual(result["format"], "tune-verdict-plan/1")
        rows = result["rows"]
        self.assertEqual([(r["changed_percent"], r["changed_items"]) for r in rows],
                         [(2.0, 8.0), (10.0, 40.0)])
        self.assertIn("%g points" % rows[1]["smallest_gain_points"], text)
        self.assertIn("%d" % rows[1]["items_needed"], text)
        self.assertIn("none: the gain is more than the items changed", text)
        self.assertIsNone(rows[0]["items_needed"])
        called = tool(mcp.Server(), "plan", {"items": 400, "gain": 3, "changed": [2, 10]})
        self.assertFalse(called["isError"])
        self.assertEqual(called["structuredContent"], result)

    def test_an_eval_file_is_counted(self):
        code, out, _ = call("plan", "--eval", EVAL, "--json")
        self.assertEqual(code, 0)
        self.assertEqual((json.loads(out)["items"], json.loads(out)["eval"]), (24, EVAL))
        code, text, _ = call("plan", "--eval", EVAL)
        self.assertIn("24 items in %s" % EVAL, text)
        self.assertIn("none", text)

    def test_refused(self):
        folder = Path(tempfile.mkdtemp(prefix="tune-verdict-plan-"))
        self.addCleanup(shutil.rmtree, folder, True)
        bad = folder / "bad.jsonl"
        bad.write_text('{"id": "a", "prompt": "p"}\n')
        code, _, err = call("plan", "--eval", str(bad))
        self.assertEqual(code, 2)
        self.assertIn('"answer" must be a non-empty string', err)
        for argv, words in ((["--items", "4", "--eval", EVAL], "not allowed with argument"),
                            ([], "one of the arguments --eval --items is required"),
                            (["--items", "0"], "--items must be 1 to 100000"),
                            (["--items", "9", "--changed", "0"], "--changed must be 0.1 to 100"),
                            (["--items", "9", "--power", "1"], "--power must be 0.5 to 0.99"),
                            (["--items", "9", "--runs", "0"], "--runs must be 1 to 10000")):
            with self.subTest(argv):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
                    call("plan", *argv)
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(words, err.getvalue())
        server = mcp.Server()
        for arguments, words in (({"items": 4, "eval": EVAL}, "not allowed with argument"),
                                 ({}, "one of the arguments --eval --items is required"),
                                 ({"items": 400, "changed": []}, "argument changed"),
                                 ({"items": "400"}, "argument items: a number is required"),
                                 ({"items": 400, "power": 2}, "--power must be"),
                                 ({"items": 400, "seed": 1}, "unknown argument: seed"),
                                 ({"eval": str(bad)}, '"answer" must be')):
            with self.subTest(arguments):
                called = tool(server, "plan", arguments)
                self.assertTrue(called["isError"])
                self.assertIn(words, called["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
