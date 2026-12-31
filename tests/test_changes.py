# SPDX-License-Identifier: Apache-2.0
"""tune-verdict changes: every change against the original, over repeated runs of each."""
import copy
import json
import os
import random
import tempfile
import unittest

try:
    from fixtures import ROOT, call, run_obj
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call, run_obj
from tune_verdict import stats

SAVED = os.path.join(ROOT, "tests", "data", "deepeval")  # written by DeepEval 4.3.7


def draw(rng, chances, repeats, shift=0.0):
    """Runs of 0/1 scores; SHIFT moves every item of one run together."""
    out = []
    for _ in range(repeats):
        moved = rng.gauss(0, shift) if shift else 0.0
        out.append([int(rng.random() < c + moved) for c in chances])
    return out


class StatsTest(unittest.TestCase):
    def test_t_matches_published_critical_values(self):
        for t, df in ((12.7062, 1), (4.30265, 2), (2.22814, 10), (2.00958, 49), (1.95996, 1e7)):
            self.assertAlmostEqual(stats.t_two_sided(t, df), 0.05, places=5)
        self.assertAlmostEqual(stats.t_two_sided(1.0, 1), 0.5, places=9)
        self.assertEqual(stats.t_two_sided(0.0, 5), 1.0)

    def test_repeated_by_hand(self):
        # Items' means differ by 1, 0, 1, 0: variance 1/3 over 4 items. Every repeat is the same,
        # so nothing is added for a shift: t = 0.5 / sqrt(1/12) with 3 degrees of freedom.
        a, b = [[0, 0, 0, 1]] * 2, [[1, 0, 1, 1]] * 2
        p, shift = stats.repeated(a, b)
        self.assertEqual(shift, 0.0)
        self.assertAlmostEqual(p, stats.t_two_sided(0.5 / (1 / 12) ** 0.5, 3))

    def test_a_pure_shift_is_seen_as_one(self):
        # The items move together from run to run, so all of the noise is between runs.
        a = [[0.1, 0.2, 0.3], [0.3, 0.4, 0.5]]
        b = [[0.4, 0.5, 0.6], [0.6, 0.7, 0.8]]
        p, shift = stats.repeated(a, b)
        self.assertAlmostEqual(shift, 1.0)
        self.assertAlmostEqual(p, stats.t_two_sided(0.3 / 0.02 ** 0.5, 2))

    def test_uneven_repeats_keep_their_own_degrees_of_freedom(self):
        # B never moves, so all the noise is A's: variance 0.02 / 2 with 1 degree
        # of freedom, however often B was run.
        a = [[0.1, 0.2, 0.3], [0.3, 0.4, 0.5]]
        p, _ = stats.repeated(a, [[0.6, 0.7, 0.8]] * 9)
        self.assertAlmostEqual(p, stats.t_two_sided(0.4 / 0.01 ** 0.5, 1))

    def test_no_gap_is_p_one(self):
        self.assertEqual(stats.repeated([[0, 1], [1, 0]], [[1, 0], [0, 1]]), (1.0, 0.0))

    def test_false_claims_stay_rare_with_and_without_a_shift(self):
        rng = random.Random(7)
        for shift in (0.0, 0.1):
            false = 0
            for _ in range(600):
                chances = [rng.uniform(0.2, 0.8) for _ in range(40)]
                p, _ = stats.repeated(draw(rng, chances, 4, shift), draw(rng, chances, 4, shift))
                false += p <= 0.05
            self.assertLessEqual(false, 42, shift)  # 30 expected at 5%; 42 is +2.2 deviations


class ChangesTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def version(self, name, objects):
        folder = os.path.join(self.dir.name, name)
        os.makedirs(folder)
        for i, obj in enumerate(objects):
            with open(os.path.join(folder, "%d.json" % i), "w", encoding="utf-8") as handle:
                json.dump(obj, handle)
        return folder

    def runs(self, name, chances, repeats=5, seed=1):
        rng = random.Random("%s%d" % (name, seed))
        return self.version(name, [run_obj("%s-%d" % (name, i), s)
                                   for i, s in enumerate(draw(rng, chances, repeats))])

    def test_better_worse_and_cannot_tell(self):
        folders = [self.runs("original", [0.5] * 60), self.runs("good", [0.9] * 60),
                   self.runs("bad", [0.1] * 60), self.runs("copy", [0.5] * 60)]
        code, out, err = call("changes", "--json", *folders)
        result = json.loads(out)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(result["format"], "tune-verdict-changes/1")
        self.assertEqual({r["name"]: r["result"] for r in result["changes"]},
                         {"good": "better", "bad": "worse", "copy": "can't tell"})
        self.assertEqual(result["better"], ["good"])
        code, out, _ = call("changes", *folders)
        self.assertEqual(code, 0)
        self.assertIn("Better than original: good.", out)
        self.assertIn("Corrected for 3 comparisons", out)

    def test_exit_1_when_no_change_is_better(self):
        code, out, _ = call("changes", self.runs("original", [0.5] * 60),
                            self.runs("bad", [0.1] * 60))
        self.assertEqual(code, 1)
        self.assertIn("No change is better than original beyond the noise.", out)

    def test_the_number_of_changes_is_corrected_for(self):
        # 8 items all won: p = 2/2**8 = 0.0078, clear alone and not among ten changes.
        original = self.version("original", [run_obj("o", [0] * 8)])
        good = self.version("good", [run_obj("g", [1] * 8)])
        copies = [self.version("copy%d" % i, [run_obj("c", [0] * 8)]) for i in range(9)]
        self.assertEqual(call("changes", original, good)[0], 0)
        self.assertEqual(call("changes", original, good, *copies)[0], 1)

    def test_a_few_items_all_won_are_not_enough(self):
        # Without noise to measure t would be infinite; the paired test still wants more items.
        folders = [self.version("original", [run_obj("o", [0] * 4)] * 3),
                   self.version("good", [run_obj("g", [1] * 4)] * 3)]
        result = json.loads(call("changes", "--json", *folders)[1])
        self.assertEqual(result["changes"][0]["p"], 0.125)
        self.assertEqual(result["changes"][0]["result"], "can't tell")

    def test_notes_say_when_repeats_are_too_few(self):
        for repeats, words in ((1, "With one repeat"), (2, "Two repeats show"), (3, None)):
            out = call("changes", self.runs("original%d" % repeats, [0.5] * 20, repeats),
                       self.runs("change%d" % repeats, [0.5] * 20, repeats))[1]
            self.assertEqual("Give at least 3" in out, words is not None, repeats)
            self.assertIn(words or "", out)
        uneven = call("changes", self.runs("three", [0.5] * 20, 3),
                      self.runs("seven", [0.5] * 20, 7))[1]
        self.assertIn("Give every version the same number of repeats", uneven)
        result = json.loads(call("changes", "--json", self.runs("a", [0.5] * 20, 1),
                                 self.runs("b", [0.5] * 20, 4))[1])
        self.assertIsNone(result["changes"][0]["shift"])

    def test_deepeval_files_are_read_as_saved(self):
        code, out, err = call("changes", "--json", os.path.join(SAVED, "original"),
                              os.path.join(SAVED, "short"))
        result = json.loads(out)
        self.assertEqual((code, err), (1, ""))
        self.assertEqual((result["metric"], result["items"]), ("Fact", 4))
        self.assertEqual((result["original"]["score"], result["changes"][0]["score"]), (0.5, 0.625))

    def refused(self, words, *argv):
        code, out, err = call("changes", *argv)
        self.assertEqual((code, out), (2, ""))
        self.assertIn(words, err)

    def test_deepeval_files_that_cannot_be_judged_are_refused(self):
        with open(os.path.join(SAVED, "original", "repeat-1.json"), encoding="utf-8") as handle:
            saved = json.load(handle)
        good = os.path.join(SAVED, "original")

        def edited(name, edit):
            obj = copy.deepcopy(saved)
            edit(obj)
            return self.version(name, [obj])
        case = lambda o: o["testCases"][1]
        self.refused("gave no score", good, edited(
            "missing", lambda o: case(o)["metricsData"][0].update(score=None)))
        self.refused("same input", good, edited(
            "twice", lambda o: case(o).update(input="question 0")))
        self.refused("conversational", good, edited(
            "talk", lambda o: o["conversationalTestCases"].append({})))
        self.refused("not a test run file", good, edited("odd", lambda o: case(o).pop("input")))
        two = edited("two", lambda o: [c["metricsData"].append(
            {"name": "Other", "score": 1.0}) for c in o["testCases"]])
        self.refused("choose one metric with --metric: Fact, Other", two, good)
        self.assertEqual(call("changes", "--metric", "Fact", two, good)[0], 1)
        self.refused("no metric 'None such'", "--metric", "None such", two, good)

    def test_lower_is_better(self):
        low, high = self.runs("low", [0.1] * 60), self.runs("high", [0.9] * 60)
        code, out, _ = call("changes", "--lower-is-better", "--json", high, low)
        result = json.loads(out)
        self.assertEqual((code, result["better"], result["lower_is_better"]), (0, ["low"], True))
        code, out, _ = call("changes", "--lower-is-better", low, high)
        self.assertEqual(code, 1)
        self.assertIn("lower is better", out)
        self.assertRegex(out, r"high .* worse")

    def test_a_metric_that_passes_low_scores_needs_the_flag(self):
        def cost(name, score):
            return self.version(name, [{"testCases": [
                {"input": "q%d" % i, "metricsData": [{"name": "Cost", "score": score,
                 "threshold": 0.5, "success": score <= 0.5}]} for i in range(12)]}] * 3)
        cheap, dear = cost("cheap", 0.0), cost("dear", 1.0)
        self.refused("give --lower-is-better", cheap, dear)
        code, out, _ = call("changes", "--lower-is-better", "--json", dear, cheap)
        self.assertEqual((code, json.loads(out)["better"]), (0, ["cheap"]))
        saved = os.path.join(SAVED, "original")
        self.refused("leave out --lower-is-better", "--lower-is-better", saved,
                     os.path.join(SAVED, "short"))

    def test_other_input_errors(self):
        a = self.version("a", [run_obj("a", [0, 1])])
        self.refused("not a folder", a, os.path.join(self.dir.name, "none"))
        self.refused("no .json results files", a, self.version("empty", []))
        self.refused("both named 'a'", a, a)
        self.refused("other items", a, self.version("more", [run_obj("m", [0, 1, 1])]))
        self.refused("at least two", self.version("one", [run_obj("x", [0])]),
                     self.version("uno", [run_obj("x", [1])]))
        self.refused("--metric is for DeepEval's files", "--metric", "Fact", a,
                     self.version("b", [run_obj("b", [0, 1])]))


if __name__ == "__main__":
    unittest.main()
