# SPDX-License-Identifier: Apache-2.0
"""Settings: runs that share every knob but the seed, judged over their seeds."""
import glob
import itertools
import json
import math
import os
import unittest

try:
    from fixtures import ROOT, call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call
from tune_verdict import engine, mcp, stats
from tune_verdict.cli import load_run
from tune_verdict.verdict import decide, parse_run

SEEDS = os.path.join(ROOT, "tests", "data", "seeds")
SEED_RUNS = sorted(f for f in glob.glob(os.path.join(SEEDS, "r*.json")))
SEED_BASE = os.path.join(SEEDS, "base.json")


def run(name, scores, **knobs):
    return parse_run({"format": "tune-verdict-run/1", "run": name, "knobs": knobs,
                      "scores": {"item-%03d" % i: s for i, s in enumerate(scores)}}, name)


def pass_fail(right, n=200):
    return [1] * right + [0] * (n - right)


class StatsKnownAnswerTest(unittest.TestCase):
    def test_split_test_counts_every_split(self):
        self.assertAlmostEqual(stats.split_test([0.9, 0.8], [0.5, 0.4]), 2 / 6)
        self.assertAlmostEqual(stats.split_test([0.9, 0.91, 0.92, 0.93],
                                                [0.5, 0.51, 0.52, 0.53]), 2 / 70)
        self.assertEqual(stats.split_test([0.7, 0.7], [0.7, 0.7]), 1.0)

    def test_split_test_matches_a_direct_count(self):
        a, b = [0.9, 0.6, 0.85, 0.8], [0.7, 0.75, 0.5, 0.65, 0.55]
        pooled = a + b
        gap = lambda pick: abs(sum(pick) / 4 - (sum(pooled) - sum(pick)) / 5)
        observed = gap(a)
        count = sum(1 for pick in itertools.combinations(pooled, 4)
                    if gap(pick) >= observed - 1e-12)
        self.assertAlmostEqual(stats.split_test(a, b), count / math.comb(9, 4))

    def test_split_test_draws_at_random_past_the_limit(self):
        a, b = [0.9, 0.6, 0.85, 0.8], [0.7, 0.75, 0.5, 0.65, 0.55]
        exact = stats.split_test(a, b)
        drawn = stats.split_test(a, b, exact_up_to=0)
        self.assertNotEqual(exact, drawn)
        self.assertLess(abs(exact - drawn), 0.02)
        self.assertEqual(drawn, stats.split_test(a, b, exact_up_to=0))

    def test_sign_test(self):
        self.assertEqual(stats.sign_test([0.1] * 6), 0.03125)
        self.assertEqual(stats.sign_test([0.1] * 5), 0.0625)
        self.assertEqual(stats.sign_test([0.1] * 5 + [0, 0]), 0.0625)
        self.assertEqual(stats.sign_test([0, 0]), 1.0)
        self.assertAlmostEqual(stats.sign_test([1, 1, 1, -1]), 2 * 5 / 16)

    def test_fewest_seeds(self):
        self.assertEqual(stats.fewest_seeds(0.05), 4)   # 2/70 = 0.029; 2/20 = 0.1
        self.assertEqual(stats.fewest_seeds(0.01), 5)   # 2/252 = 0.0079
        self.assertEqual(stats.fewest_seeds(0.1), 3)

    def test_grouped_flip_is_the_sign_flip_test(self):
        diffs = [0.5, 0.5, -0.5, 0.25, 0.25, 0.25, 0, 0, 1, -0.25]
        nonzero = [d for d in diffs if d]
        observed = abs(sum(diffs))
        exact = sum(1 for signs in itertools.product((1, -1), repeat=len(nonzero))
                    if abs(sum(s * d for s, d in zip(signs, nonzero))) >= observed - 1e-12)
        exact /= 2 ** len(nonzero)
        found = stats.grouped_flip(diffs)
        self.assertLess(abs(found - exact), 3 * math.sqrt(exact * (1 - exact) / 10000))
        self.assertEqual(stats.grouped_flip([0, 0, 0]), 1.0)
        self.assertEqual(found, stats.grouped_flip(diffs))


class GroupingTest(unittest.TestCase):
    def test_runs_are_grouped_by_every_knob_but_the_seed(self):
        runs = [run("a0", pass_fail(150), rank=4, learning_rate=1e-4, seed=0),
                run("a1", pass_fail(170), rank=4, learning_rate=1e-4, seed=1),
                run("b0", pass_fail(160), rank=16, learning_rate=1e-4, seed=0),
                run("c0", pass_fail(100), rank=4, learning_rate=1e-3, seed=7)]
        s = decide(runs)["settings"]
        self.assertEqual(s["knobs"], ["learning_rate", "rank"])
        rows = {t["setting"]: t for t in s["rows"]}
        self.assertEqual(sorted(rows), ["learning_rate=0.0001 rank=16", "learning_rate=0.0001 rank=4",
                                        "learning_rate=0.001 rank=4"])
        a = rows["learning_rate=0.0001 rank=4"]
        self.assertEqual((a["runs"], a["seeds"]), (["a0", "a1"], [0, 1]))
        self.assertAlmostEqual(a["score"], 0.8)
        self.assertEqual(a["spread"], [0.75, 0.85])
        self.assertEqual(a["knobs"], {"learning_rate": 0.0001, "rank": 4})
        self.assertEqual(rows["learning_rate=0.001 rank=4"]["seeds"], [7])

    def test_one_setting_is_named_every_run(self):
        runs = [run("s0", pass_fail(150), rank=4, seed=0), run("s1", pass_fail(160), rank=4, seed=1)]
        s = decide(runs)["settings"]
        self.assertEqual([t["setting"] for t in s["rows"]], ["every run"])
        self.assertEqual((s["winner"], s["reason"]), ("every run", "Every run has the same setting."))

    def test_no_seeds_or_one_run_per_setting_gives_no_settings(self):
        without = [run("a", pass_fail(150), rank=4), run("b", pass_fail(160), rank=8)]
        self.assertIsNone(decide(without)["settings"])
        one_each = [run("a", pass_fail(150), rank=4, seed=0), run("b", pass_fail(160), rank=8, seed=0)]
        self.assertIsNone(decide(one_each)["settings"])
        mixed = [run("a0", pass_fail(150), rank=4, seed=0), run("a1", pass_fail(150), rank=4)]
        self.assertIsNone(decide(mixed)["settings"])


class SeedNoiseTest(unittest.TestCase):
    def four_and_four(self, high, low, n=200):
        return ([run("good%d" % i, pass_fail(r, n), rank=4, seed=i) for i, r in enumerate(high)]
                + [run("poor%d" % i, pass_fail(r, n), rank=16, seed=i) for i, r in enumerate(low)])

    def test_a_setting_worse_beyond_both_noises(self):
        v = decide(self.four_and_four([180, 182, 184, 186], [120, 122, 124, 126]))
        s = v["settings"]
        poor = next(t for t in s["rows"] if t["setting"] == "rank=16")
        self.assertAlmostEqual(poor["vs_best"]["p_seeds"], 2 / 70)
        self.assertLess(poor["vs_best"]["p_items"], 0.0001)
        self.assertEqual(poor["vs_best"]["p"], poor["vs_best"]["p_seeds"])
        self.assertEqual((poor["status"], s["winner"], s["supported"]), ("worse", "rank=4", True))
        self.assertIn("rank=4 scores better than every other setting beyond the seed noise",
                      s["reason"])

    def test_one_seed_inside_the_other_setting_keeps_them_tied(self):
        v = decide(self.four_and_four([180, 182, 184, 121], [120, 122, 124, 126]))
        poor = next(t for t in v["settings"]["rows"] if t["setting"] == "rank=16")
        self.assertGreater(poor["vs_best"]["p_seeds"], 0.05)
        self.assertEqual(poor["status"], "tied")
        self.assertIsNone(v["settings"]["winner"])

    def test_the_item_noise_can_be_the_limit(self):
        # Every run of one setting is above every run of the other, but by two items in 20.
        v = decide(self.four_and_four([12, 12, 12, 11], [10, 10, 10, 9], n=20))
        poor = next(t for t in v["settings"]["rows"] if t["setting"] == "rank=16")
        self.assertAlmostEqual(poor["vs_best"]["p_seeds"], 2 / 70)
        self.assertGreater(poor["vs_best"]["p_items"], 0.05)
        self.assertEqual(poor["vs_best"]["p"], poor["vs_best"]["p_items"])
        self.assertEqual(poor["status"], "tied")

    def test_two_settings_need_four_seeds_each(self):
        three = self.four_and_four([180, 182, 184], [120, 122, 124])
        v = decide(three)["settings"]
        self.assertAlmostEqual(v["rows"][0]["vs_best"]["p_seeds"], 2 / 20)
        self.assertIn("no two settings can be told apart beyond the seed noise: that takes 4 seeds "
                      "in each.", v["reason"])
        self.assertNotIn("told apart", decide(self.four_and_four(
            [180, 182, 184, 186], [120, 122, 124, 126]))["settings"]["reason"])

    def test_holm_runs_over_the_larger_p_values(self):
        runs = self.four_and_four([180, 182, 184, 186], [120, 122, 124, 126])
        runs += [run("mid%d" % i, pass_fail(r), rank=8, seed=i)
                 for i, r in enumerate([150, 152, 154, 156])]
        s = decide(runs)["settings"]
        found = sorted(t["vs_best"]["p"] for t in s["rows"] if t["status"] != "best")
        self.assertEqual(found, [2 / 70, 2 / 70])
        # Each alone would be worse, but Holm needs the smaller of two below 0.025: 2/70 is not,
        # and the reason says 5 seeds are needed with two comparisons.
        self.assertIn("that takes 5 seeds in each, with Holm's correction across the 2 "
                      "comparisons with the best.", s["reason"])
        self.assertEqual([t["status"] for t in s["rows"] if t["status"] != "best"], ["tied", "tied"])

    def test_against_the_base_needs_six_seeds(self):
        base = run("base", pass_fail(20))
        five = [run("t%d" % i, pass_fail(150 + i), rank=4, seed=i) for i in range(5)]
        v = decide(five, base=base)["settings"]
        row = v["rows"][0]
        self.assertEqual((row["vs_base"]["p_seeds"], row["vs_base"]["result"]), (0.0625, "same"))
        self.assertTrue(v["reason"].endswith(" No setting can beat the base over its seeds with "
                                             "fewer than 6 seeds."))
        six = five + [run("t5", pass_fail(155), rank=4, seed=5)]
        v = decide(six, base=base)["settings"]
        self.assertEqual((v["rows"][0]["vs_base"]["p_seeds"], v["rows"][0]["vs_base"]["result"]),
                         (0.03125, "better"))
        self.assertTrue(v["supported"])
        self.assertEqual(v["reason"], "Every run has the same setting. It beats the base over its "
                                      "seeds beyond the noise.")


class StoppedTest(unittest.TestCase):
    """Runs the blow-up alarm stopped, counted in their settings."""

    def test_the_knob_record_is_the_run_files(self):
        sweep = os.path.join(ROOT, "tests", "data", "sweep")
        checked = 0
        for name in sorted(os.listdir(sweep)):
            path = os.path.join(sweep, name)
            if name == "base" or not os.path.isfile(os.path.join(path, "run.json")):
                continue
            with open(os.path.join(path, "job.json"), encoding="utf-8") as handle:
                job = json.load(handle)["knobs"]
            with open(os.path.join(path, "run.json"), encoding="utf-8") as handle:
                self.assertEqual(engine.knob_record(job), json.load(handle)["knobs"], name)
            checked += 1
        self.assertEqual(checked, 4)
        full = engine.knob_record({"fine_tune_type": "full", "rank": 8, "lora_alpha": 16, "seed": 1})
        self.assertEqual(full, {"fine_tune_type": "full", "seed": 1})

    def mixed(self):
        good = [run("g%d" % i, pass_fail(r), rank=16, seed=i)
                for i, r in enumerate([120, 122, 124, 126])]
        lucky = [run("l0", pass_fail(190), rank=4, seed=0), run("l1", pass_fail(190), rank=4, seed=1)]
        lost = [{"run": "l2", "knobs": {"rank": 4, "seed": 2}},
                {"run": "l3", "knobs": {"rank": 4, "seed": 3}}]
        return good + lucky, lost

    def test_a_stopped_seed_counts_as_every_item_wrong(self):
        runs, lost = self.mixed()
        s = decide(runs, stopped=lost)["settings"]
        rows = {t["setting"]: t for t in s["rows"]}
        lucky = rows["rank=4"]
        self.assertEqual((lucky["runs"], lucky["seeds"]), (["l0", "l1"], [0, 1]))
        self.assertEqual(lucky["stopped"], [{"run": "l2", "seed": 2}, {"run": "l3", "seed": 3}])
        self.assertAlmostEqual(lucky["score"], (0.95 + 0.95) / 4)
        self.assertEqual(lucky["spread"], [0.0, 0.95])
        self.assertEqual(s["best"], "rank=16")
        good = [0.6, 0.61, 0.62, 0.63]
        self.assertEqual(lucky["vs_best"]["p_seeds"], stats.split_test(good, [0.95, 0.95, 0.0, 0.0]))
        self.assertEqual(s["notes"][0], "2 runs the blow-up alarm stopped count in their settings "
                                        "as runs that got every item wrong: they left no model to use.")
        # Left out, the two finished seeds would make rank 4 the best setting.
        self.assertEqual(decide(runs)["settings"]["best"], "rank=4")

    def test_a_setting_whose_every_seed_stopped_is_judged(self):
        good = [run("g%d" % i, pass_fail(r), rank=4, seed=i) for i, r in enumerate([180, 182, 184, 186])]
        lost = [{"run": "x%d" % i, "knobs": {"rank": 16, "seed": i}} for i in range(4)]
        s = decide(good, base=run("base", pass_fail(20)), stopped=lost)["settings"]
        gone = next(t for t in s["rows"] if t["setting"] == "rank=16")
        self.assertEqual((gone["runs"], gone["score"], gone["spread"], gone["cost"]), ([], 0.0, [0.0, 0.0], None))
        self.assertEqual(len(gone["stopped"]), 4)
        self.assertAlmostEqual(gone["vs_best"]["p_seeds"], 2 / 70)
        self.assertEqual(gone["status"], "worse")
        self.assertEqual((gone["vs_base"]["p_seeds"], gone["vs_base"]["result"]), (0.125, "same"))

    def test_continuous_scores_do_not_count_stopped_runs(self):
        runs = [run("a%d" % i, [0.5 + 0.01 * i] * 10, rank=4, seed=i) for i in range(2)]
        runs += [run("b0", [0.4] * 10, rank=8, seed=0)]
        lost = [{"run": "a9", "knobs": {"rank": 4, "seed": 9}},
                {"run": "c0", "knobs": {"rank": 16, "seed": 0}},
                {"run": "c1", "knobs": {"rank": 16, "seed": 1}}]
        s = decide(runs, stopped=lost)["settings"]
        rows = {t["setting"]: t for t in s["rows"]}
        self.assertEqual(sorted(rows), ["rank=4", "rank=8"])
        self.assertEqual(rows["rank=4"]["stopped"], [{"run": "a9", "seed": 9}])
        self.assertAlmostEqual(rows["rank=4"]["score"], 0.505)
        self.assertIn("3 runs the blow-up alarm stopped are not counted", s["notes"][0])

    def test_the_run_verdict_ignores_stopped_runs(self):
        runs, lost = self.mixed()
        base = run("base", pass_fail(20))
        with_lost, without = decide(runs, base=base, stopped=lost), decide(runs, base=base)
        with_lost.pop("settings"), without.pop("settings")
        self.assertEqual(with_lost, without)
        no_seed = decide(runs, stopped=[{"run": "z", "knobs": {"rank": 4}}])["settings"]
        self.assertEqual(no_seed, decide(runs)["settings"])

    def test_text_names_the_stopped_seeds(self):
        runs, lost = self.mixed()
        from tune_verdict.cli import render
        text = render(decide(runs, stopped=lost))
        self.assertIn("rank=4   4 (2 stopped)  0.475", text)


class TwoSeedSweepTest(unittest.TestCase):
    """The acceptance sweep: two seeds per setting, a base, 400 pass/fail items."""

    def setUp(self):
        self.runs = [load_run(f) for f in SEED_RUNS]
        self.base = load_run(SEED_BASE)

    def test_two_seeds_claim_nothing_and_say_how_many_are_needed(self):
        s = decide(self.runs, base=self.base)["settings"]
        self.assertEqual(len(s["rows"]), 5)
        self.assertTrue(all(t["seeds"] == [0, 1] for t in s["rows"]))
        self.assertEqual([t["status"] for t in s["rows"]].count("worse"), 0)
        self.assertEqual({t["vs_base"]["result"] for t in s["rows"]}, {"same"})
        self.assertEqual((s["winner"], s["supported"]), (None, False))
        # Five settings: Holm needs 0.05 / 4 against the best (5 seeds: 2/252) and 0.05 / 5
        # against the base (8 seeds: 2/256).
        self.assertIn("With at most 2 seeds in a setting, no two settings can be told apart beyond "
                      "the seed noise: that takes 5 seeds in each, with Holm's correction across "
                      "the 4 comparisons with the best.", s["reason"])
        self.assertIn("No setting can beat the base over its seeds with fewer than 8 seeds, with "
                      "Holm's correction across the 5 settings.", s["reason"])
        self.assertEqual(s["notes"], ["Two settings can be told apart beyond the seed noise only "
                                      "with at least 4 seeds in each, and a setting can beat the "
                                      "base only with at least 6, at alpha 0.05 before the "
                                      "correction for several comparisons."])

    def test_the_run_verdict_is_what_the_version_without_settings_gave(self):
        with open(os.path.join(SEEDS, "verdict-without-settings.json"), encoding="utf-8") as h:
            before = json.load(h)
        # The same runs in the order the sweep trained them, which is the order it judged them.
        order = [t["run"] for t in before["runs"]]
        runs = sorted(self.runs, key=lambda r: order.index(r["run"]))
        now = decide(runs, base=self.base)
        self.assertIsNotNone(now.pop("settings"))
        self.assertEqual(json.loads(json.dumps(now)), before)

    def test_text_json_and_mcp_carry_the_settings(self):
        code, text, _ = call("verdict", "--base", SEED_BASE, *SEED_RUNS)
        self.assertEqual(code, 1)
        self.assertIn("\nSettings: runs that share every knob but the seed (these differ: "
                      "learning_rate, lora_alpha, rank).\n", text)
        self.assertIn("learning_rate=0.0003 lora_alpha=8.0 rank=4    2      0.917  0.877-0.958  "
                      "best", text)
        self.assertIn("tied (p=0.3333, seeds)", text)
        code, out, _ = call("verdict", "--json", "--base", SEED_BASE, *SEED_RUNS)
        self.assertEqual(code, 1)
        found = mcp.Server().verdict({"runs": SEED_RUNS, "base": SEED_BASE})
        self.assertEqual(found, json.loads(out))
        self.assertEqual(found["settings"]["best"], "learning_rate=0.0003 lora_alpha=8.0 rank=4")


if __name__ == "__main__":
    unittest.main()
