# SPDX-License-Identifier: Apache-2.0
"""The MLX engine: eval files, knobs, refusals, the run file, and a live run where MLX is present."""
import json
import os
import shutil
import tempfile
import unittest

try:
    from fixtures import ROOT, call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call
from tune_verdict import engine, evalset

DATES = os.path.join(ROOT, "tests", "data", "dates")
EVAL = os.path.join(DATES, "eval.jsonl")
RECORDED = os.path.join(ROOT, "tests", "data", "mlx-run")
LIVE_MODEL = os.environ.get("TUNE_VERDICT_MLX_MODEL")


def lines(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class Scratch(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="tune-verdict-engine-")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path


class AtomicWriteTest(Scratch):
    """Result files are complete or as they were: a failed write leaves no half file behind."""

    def test_a_write_replaces_the_file_whole(self):
        path = os.path.join(self.dir, "run.json")
        engine.write_json(path, {"a": 1})
        engine.write_json(path, {"b": [1, 2]})
        with open(path, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), {"b": [1, 2]})
        self.assertEqual(os.listdir(self.dir), ["run.json"])

    def test_a_failed_write_keeps_the_old_file_and_leaves_no_temporary_file(self):
        path = os.path.join(self.dir, "sweep.json")
        engine.write_json(path, {"runs": ["r1"]})
        with self.assertRaises(TypeError):  # json.dump has written part of the text by then
            engine.write_json(path, {"runs": ["r1", "r2"], "verdict": object()})
        with open(path, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), {"runs": ["r1"]})
        self.assertEqual(os.listdir(self.dir), ["sweep.json"])

    def test_a_failed_first_write_leaves_nothing(self):
        with self.assertRaises(TypeError):
            engine.write_json(os.path.join(self.dir, "export.json"), {"x": object()})
        self.assertEqual(os.listdir(self.dir), [])

    def test_no_result_file_is_written_in_place(self):
        package = os.path.join(ROOT, "tune_verdict")
        for name in sorted(os.listdir(package)):
            if name.endswith(".py"):
                with open(os.path.join(package, name), encoding="utf-8") as handle:
                    text = handle.read()
                for result in ("job.json", "run.json", "sweep.json", "export.json"):
                    with self.subTest(name, result=result):
                        self.assertNotRegex(text, r'open\([^)]*"%s"[^)]*"w"' % result)


class EvalSetTest(Scratch):

    def test_reads_the_date_items(self):
        items = evalset.load(EVAL)
        self.assertEqual(len(items), 24)
        self.assertEqual(set(items[0]), {"id", "messages", "answer"})

    def test_refusals_name_the_line(self):
        cases = {
            '{"id": "a", "prompt": "q"}\n': "line 1: \"answer\" must be a non-empty string",
            '{"id": "a", "prompt": "q", "answer": "x"}\n{"id": "a", "prompt": "q", "answer": "y"}\n':
                "line 2: id 'a' is used twice",
            '{"id": "a", "prompt": "q", "messages": [], "answer": "x"}\n':
                "give exactly one of",
            '{"id": "a", "messages": [{"role": "user"}], "answer": "x"}\n': "\"messages\" must be",
            'not json\n': "line 1: not JSON",
            '\n\n': "no items",
        }
        for text, words in cases.items():
            with self.assertRaises(evalset.EvalError) as caught:
                evalset.load(self.write("e.jsonl", text))
            self.assertIn(words, str(caught.exception))

    def test_scoring(self):
        self.assertEqual(evalset.score("\n 2014-03-16 \nextra", "2014-03-16", "exact"), 1)
        self.assertEqual(evalset.score("The date is 2014-03-16.", "2014-03-16", "exact"), 0)
        self.assertEqual(evalset.score("The date is 2014-03-16.", "2014-03-16", "contains"), 1)
        self.assertEqual(evalset.score("", "x", "exact"), 0)


class KnobsTest(unittest.TestCase):

    def test_alpha_becomes_mlx_scale(self):
        knobs = dict(engine.KNOBS, rank=4, lora_alpha=8.0, iters=30)
        cfg = engine.mlx_config(knobs, "m", "d", "a")
        self.assertEqual(cfg["lora_parameters"], {"rank": 4, "scale": 2.0, "dropout": 0.0})
        self.assertEqual((cfg["val_batches"], cfg["save_every"]), (-1, 31))
        self.assertEqual(engine.run_name(knobs), "r4-a8-lr0.0001-i30")

    def test_full_fine_tune_has_no_lora_settings(self):
        knobs = dict(engine.KNOBS, fine_tune_type="full")
        self.assertNotIn("lora_parameters", engine.mlx_config(knobs, "m", "d", "a"))
        self.assertEqual(engine.run_name(knobs), "full-lr0.0001-i1000")
        self.assertEqual(engine.run_name(knobs, base=True), "base")


class RefusalTest(Scratch):

    def test_refused_before_any_work(self):
        busy = os.path.join(self.dir, "busy")
        os.mkdir(busy)
        self.write(os.path.join("busy", "x"), "")
        fresh = os.path.join(self.dir, "fresh")
        cases = [
            (["--data", DATES, "--out", busy], "not an empty folder"),
            (["--data", self.dir, "--out", fresh], "no train.jsonl"),
            (["--out", fresh], "give --data"),
            (["--data", DATES, "--base", "--out", fresh], "not both"),
        ]
        for extra, words in cases:
            code, out, err = call("run", "--model", "m", "--eval", EVAL, *extra)
            self.assertEqual((code, out), (2, ""), extra)
            self.assertIn(words, err)
            self.assertFalse(os.path.exists(fresh))

    def test_bad_eval_file_is_refused(self):
        bad = self.write("e.jsonl", '{"id": "a", "prompt": "q"}\n')
        code, _, err = call("run", "--model", "m", "--eval", bad, "--base",
                            "--out", os.path.join(self.dir, "o"))
        self.assertEqual(code, 2)
        self.assertIn("\"answer\" must be a non-empty string", err)

    @unittest.skipIf(any(engine.available(n) for n in engine.ENGINES),
                     "an engine is installed here")
    def test_without_an_engine_both_install_lines_are_given(self):
        code, _, err = call("run", "--model", "m", "--eval", EVAL, "--base",
                            "--out", os.path.join(self.dir, "o"))
        self.assertEqual(code, 2)
        self.assertIn("pip install 'tune-verdict[mlx]'", err)
        self.assertIn("pip install 'tune-verdict[torch]'", err)
        self.assertFalse(os.path.exists(os.path.join(self.dir, "o")))


class RecordedRunTest(unittest.TestCase):
    """Events and outputs of a real run: gemma-3-270m-it (MLX, 8-bit), rank 4, alpha 8, 30 iterations."""

    def assemble(self, name, knobs, base):
        folder = os.path.join(RECORDED, name)
        outputs = {r["id"]: r["output"] for r in lines(os.path.join(folder, "outputs.jsonl"))}
        events = lines(os.path.join(folder, "events.jsonl"))
        return engine.assemble(evalset.load(EVAL), outputs, events, knobs, base, None,
                               "exact", "model", 1.0)

    def test_trained_run_file(self):
        knobs = dict(engine.KNOBS, rank=4, lora_alpha=8.0, iters=30)
        run = self.assemble("r4", knobs, False)
        self.assertEqual(run["run"], "r4-a8-lr0.0001-i30")
        self.assertEqual(sum(run["scores"].values()), 24)
        self.assertEqual(run["knobs"]["scale"], 2.0)
        self.assertEqual(run["cost"], 843776)
        self.assertAlmostEqual(run["val_loss"], 0.4157, places=4)
        self.assertEqual(run["engine"]["mlx-lm"], "0.32.2")

    def test_base_run_file(self):
        base = self.assemble("base", engine.KNOBS, True)
        self.assertEqual((base["run"], base["cost"], base["knobs"]), ("base", 0, {}))
        self.assertEqual(sum(base["scores"].values()), 6)
        self.assertIsNone(base["val_loss"])


@unittest.skipUnless(engine.available("mlx") and LIVE_MODEL,
                     "needs mlx-lm and TUNE_VERDICT_MLX_MODEL set to a local MLX model")
class LiveRunTest(Scratch):

    def test_train_score_and_judge(self):
        base_dir, run_dir = os.path.join(self.dir, "base"), os.path.join(self.dir, "r4")
        code, _, err = call("run", "--model", LIVE_MODEL, "--eval", EVAL, "--base",
                            "--out", base_dir)
        self.assertEqual(code, 0, err)
        code, out, err = call("run", "--model", LIVE_MODEL, "--data", DATES, "--eval", EVAL,
                              "--out", run_dir, "--rank", "4", "--lora-alpha", "8",
                              "--iters", "30", "--steps-per-eval", "10")
        self.assertEqual(code, 0, err)
        with open(os.path.join(run_dir, "run.json"), encoding="utf-8") as handle:
            run = json.load(handle)
        self.assertEqual(len(run["scores"]), 24)
        self.assertEqual(run["knobs"]["scale"], 2.0)
        self.assertGreater(run["cost"], 0)
        kinds = {e["event"] for e in lines(os.path.join(run_dir, "events.jsonl"))}
        self.assertTrue({"start", "train", "val", "trainable", "done"} <= kinds)
        self.assertTrue(os.path.isfile(os.path.join(run_dir, "adapter", "adapters.safetensors")))
        code, _, err = call("verdict", "--base", os.path.join(base_dir, "run.json"),
                            os.path.join(run_dir, "run.json"))
        self.assertIn(code, (0, 1), err)

    def test_same_seed_repeats(self):
        # The batch order comes from numpy; unseeded, the same knobs scored 20 and 16 of 24.
        found = []
        for name in ("a", "b"):
            out = os.path.join(self.dir, name)
            code, _, err = call("run", "--model", LIVE_MODEL, "--data", DATES, "--eval", EVAL,
                                "--out", out, "--rank", "4", "--learning-rate", "3e-4",
                                "--iters", "30", "--steps-per-eval", "10")
            self.assertEqual(code, 0, err)
            with open(os.path.join(out, "outputs.jsonl"), encoding="utf-8") as handle:
                outputs = handle.read()
            losses = [e["val_loss"] for e in lines(os.path.join(out, "events.jsonl"))
                      if e["event"] == "val"]
            found.append((outputs, losses))
        self.assertEqual(found[0], found[1])


if __name__ == "__main__":
    unittest.main()
