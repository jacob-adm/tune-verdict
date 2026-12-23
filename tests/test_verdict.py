# SPDX-License-Identifier: Apache-2.0
"""The verdict on real runs and on runs built to have a known answer."""
import json
import os
import shutil
import tempfile
import unittest

try:
    from fixtures import BASE, RUNS, call, run_obj
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import BASE, RUNS, call, run_obj
from tune_verdict.verdict import InputError, decide, parse_run


def parsed(obj):
    return parse_run(obj, "test")


class StudyRunsTest(unittest.TestCase):
    """Six LoRA runs of a small model on 200 date items, and the untuned model."""

    def test_runs_tied_within_the_noise(self):
        code, out, err = call("verdict", "--json", "--base", BASE, *RUNS)
        self.assertEqual((code, err), (1, ""))
        result = json.loads(out)
        self.assertIsNone(result["winner"])
        self.assertEqual(sorted(result["tied"]),
                         ["r16-lr1e-4", "r16-lr1e-5", "r4-lr1e-4", "r4-lr1e-5"])
        self.assertEqual(result["recommended"], "r4-lr1e-5")
        self.assertFalse(result["supported"])
        by_name = {r["run"]: r for r in result["runs"]}
        self.assertEqual(by_name["r4-lr1e-5"]["vs_base"]["result"], "better")
        self.assertEqual(by_name["r4-lr1e-3"]["vs_base"]["result"], "worse")
        self.assertEqual(by_name["r4-lr1e-3"]["status"], "worse")
        self.assertEqual(result["base"]["score"], 55 / 200)
        self.assertIn("It beats the base beyond the noise.", result["reason"])

    def test_text_names_the_tie_and_the_pick(self):
        code, out, _ = call("verdict", "--base", BASE, *RUNS)
        self.assertEqual(code, 1)
        self.assertIn("No single winner: 4 runs are tied with the best within the noise.", out)
        self.assertIn("Recommended: r4-lr1e-5.", out)


class KnownAnswerTest(unittest.TestCase):

    def test_one_run_better_beyond_the_noise(self):
        a = parsed(run_obj("a", [1] * 46 + [0] * 4, cost=2))
        b = parsed(run_obj("b", [1] * 40 + [0] * 10, cost=1))
        result = decide([a, b])
        self.assertEqual(result["winner"], "a")
        self.assertTrue(result["supported"])
        other = [r for r in result["runs"] if r["run"] == "b"][0]
        self.assertEqual(other["vs_best"]["p"], 2 * 0.5 ** 6)
        self.assertEqual((other["vs_best"]["only_first"], other["vs_best"]["only_second"]), (6, 0))

    def test_five_one_way_items_are_not_enough(self):
        a = parsed(run_obj("a", [1] * 45 + [0] * 5))
        b = parsed(run_obj("b", [1] * 40 + [0] * 10))
        result = decide([a, b])
        self.assertIsNone(result["winner"])
        self.assertEqual(result["recommended"], "a")
        self.assertIn("give every run a cost", result["reason"])

    def test_a_winner_that_does_not_beat_the_base_is_not_supported(self):
        a = parsed(run_obj("a", [1] * 46 + [0] * 4))
        b = parsed(run_obj("b", [1] * 40 + [0] * 10))
        base = parsed(run_obj("base", [1] * 46 + [0] * 4))
        result = decide([a, b], base=base)
        self.assertEqual(result["winner"], "a")
        self.assertFalse(result["supported"])
        self.assertIn("does not beat the base beyond the noise: keep the base", result["reason"])
        self.assertEqual(result["recommended"], "base")

    def test_tied_runs_worse_than_the_base_recommend_the_base(self):
        a = parsed(run_obj("a", [1] * 20 + [0] * 30, cost=10))
        b = parsed(run_obj("b", [1] * 19 + [0] * 31, cost=5))
        base = parsed(run_obj("base", [1] * 45 + [0] * 5))
        result = decide([a, b], base=base)
        self.assertEqual((result["winner"], result["tied"]), (None, ["a", "b"]))
        self.assertIn("b is the cheapest of them. It is worse than the base: keep the base.",
                      result["reason"])
        self.assertEqual((result["recommended"], result["supported"]), ("base", False))

    def test_the_base_is_recommended_in_text_json_and_mcp(self):
        from tune_verdict import mcp
        folder = tempfile.mkdtemp(prefix="tune-verdict-recommend-")
        self.addCleanup(shutil.rmtree, folder, True)
        files = {}
        for name, scores in (("tuned", [1] * 25 + [0] * 25), ("base", [1] * 26 + [0] * 24)):
            files[name] = os.path.join(folder, name + ".json")
            with open(files[name], "w", encoding="utf-8") as handle:
                json.dump(run_obj(name, scores), handle)
        code, text, _ = call("verdict", "--base", files["base"], files["tuned"])
        self.assertEqual(code, 1)
        self.assertIn("keep the base.\nRecommended: base.\n", text)
        code, out, _ = call("verdict", "--json", "--base", files["base"], files["tuned"])
        self.assertEqual((json.loads(out)["recommended"], json.loads(out)["winner"]),
                         ("base", "tuned"))
        found = mcp.Server().verdict({"runs": [files["tuned"]], "base": files["base"]})
        self.assertEqual(found, json.loads(out))

    def test_without_a_base_or_when_it_is_beaten_the_run_is_recommended(self):
        a = parsed(run_obj("a", [1] * 30 + [0] * 20))
        base = parsed(run_obj("base", [1] * 10 + [0] * 40))
        self.assertEqual(decide([a], base=base)["recommended"], "a")
        b = parsed(run_obj("b", [1] * 10 + [0] * 40))
        self.assertEqual(decide([a, b])["recommended"], "a")

    def test_one_run_against_the_base(self):
        a = parsed(run_obj("tuned", [1] * 30 + [0] * 20))
        base = parsed(run_obj("base", [1] * 10 + [0] * 40))
        result = decide([a], base=base)
        self.assertTrue(result["supported"])
        self.assertEqual(result["runs"][0]["vs_base"]["result"], "better")

    def test_continuous_scores_use_the_permutation_test(self):
        hi = [0.9, 0.8, 0.85, 0.95] * 10
        a = parsed(run_obj("a", hi))
        b = parsed(run_obj("b", [x - 0.3 for x in hi]))
        result = decide([a, b])
        self.assertEqual(result["scores"], "continuous")
        self.assertEqual(result["winner"], "a")
        self.assertIn("mean_difference", result["runs"][1]["vs_best"])
        self.assertEqual(result["notes"], [])


class BadInputTest(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="tune-verdict-test-")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def write(self, name, obj):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(obj if isinstance(obj, str) else json.dumps(obj))
        return path

    def test_different_items_are_refused(self):
        a = self.write("a.json", run_obj("a", [1, 0, 1]))
        b = self.write("b.json", run_obj("b", [1, 0]))
        code, out, err = call("verdict", a, b)
        self.assertEqual((code, out), (2, ""))
        self.assertIn("score different items (1 missing, 0 extra)", err)

    def test_wrong_format_names_the_file(self):
        a = self.write("a.json", run_obj("a", [1, 0, 1]))
        bad = self.write("bad.json", {"run": "x", "scores": {"i": 1}})
        code, out, err = call("verdict", a, bad)
        self.assertEqual((code, out), (2, ""))
        self.assertIn("bad.json: not a tune-verdict-run/1 object", err)

    def test_not_json_and_missing_file(self):
        a = self.write("a.json", run_obj("a", [1]))
        self.assertIn("not JSON", call("verdict", a, self.write("x.json", "{oops"))[2])
        self.assertIn("cannot be read", call("verdict", a, os.path.join(self.dir, "none.json"))[2])

    def test_one_run_alone_is_refused(self):
        a = self.write("a.json", run_obj("a", [1, 0]))
        code, _, err = call("verdict", a)
        self.assertEqual(code, 2)
        self.assertIn("give two runs, or one run and --base", err)

    def test_duplicate_names_and_bad_values(self):
        with self.assertRaises(InputError):
            decide([parsed(run_obj("a", [1])), parsed(run_obj("a", [0]))])
        for bad in ({"scores": {"i": True}}, {"scores": {"i": float("nan")}}, {"scores": {}},
                    {"cost": -1}, {"knobs": []}, {"run": "a\x1b[2Jb"}):
            obj = run_obj("a", [1])
            obj.update(bad)
            with self.assertRaises(InputError):
                parsed(obj)


if __name__ == "__main__":
    unittest.main()
