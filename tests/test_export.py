# SPDX-License-Identifier: Apache-2.0
"""tune-verdict export: which run is exported, what is refused, and how the export is compared."""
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
from tune_verdict import engine, export

DATES = os.path.join(ROOT, "tests", "data", "dates")
EVAL = os.path.join(DATES, "eval.jsonl")
LIVE_MLX = os.environ.get("TUNE_VERDICT_MLX_MODEL")
LIVE_TORCH = os.environ.get("TUNE_VERDICT_TORCH_MODEL")


def eval_ids():
    with open(EVAL, encoding="utf-8") as handle:
        return [json.loads(line)["id"] for line in handle if line.strip()]


class Folders(unittest.TestCase):

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="tune-verdict-export-"))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def run_folder(self, name, train=True, kind="lora", scores=None, engine_name="mlx"):
        folder = self.dir / name
        (folder / "adapter").mkdir(parents=True)
        job = {"model": "a-model", "engine": engine_name, "train": train, "max_tokens": 16,
               "knobs": {"fine_tune_type": kind}}
        run = {"run": name, "match": "exact", "engine": {"name": engine_name},
               "scores": scores or {i: 1 for i in eval_ids()}}
        (folder / "job.json").write_text(json.dumps(job))
        (folder / "run.json").write_text(json.dumps(run))
        return folder

    def sweep(self, recommended, base="base"):
        self.run_folder("r8-lr0.0001")
        (self.dir / "sweep.json").write_text(json.dumps(
            {"base": base, "verdict": {"recommended": recommended}}))
        return self.dir


class PickTest(Folders):

    def test_a_sweep_exports_its_recommended_run(self):
        folder, job, run = export.pick(self.sweep("r8-lr0.0001"))
        self.assertEqual((folder.name, run["run"], job["engine"]),
                         ("r8-lr0.0001", "r8-lr0.0001", "mlx"))

    def test_a_run_folder_is_exported_as_it_is(self):
        self.assertEqual(export.pick(self.run_folder("r4"))[0].name, "r4")

    def test_what_is_refused_before_anything_is_written(self):
        cases = {"the untuned model (base)": lambda: self.sweep("base"),
                 "recommends no run": lambda: self.sweep(None),
                 "has no adapter to export": lambda: self.run_folder("base", train=False),
                 "this run is full": lambda: self.run_folder("full", kind="full"),
                 "not a finished run folder": lambda: self.dir}
        for said, make in cases.items():
            with self.subTest(said):
                shutil.rmtree(self.dir)
                self.dir.mkdir()
                out = self.dir.parent / (self.dir.name + "-out")
                code, _, err = call("export", str(make()), "--eval", EVAL, "--out", str(out))
                self.assertEqual(code, 2)
                self.assertIn(said, err)
                self.assertFalse(out.exists())

    def test_the_eval_file_must_be_the_runs(self):
        folder = self.run_folder("r4", scores={"other-id": 1})
        out = self.dir / "out"
        code, _, err = call("export", str(folder), "--eval", EVAL, "--out", str(out))
        self.assertEqual(code, 2)
        self.assertIn("its item ids are not the 1 the run was scored on", err)
        self.assertFalse(out.exists())

    def test_dequantize_is_for_mlx(self):
        folder = self.run_folder("r4", engine_name="torch")
        code, _, err = call("export", str(folder), "--eval", EVAL, "--out",
                            str(self.dir / "out"), "--dequantize")
        self.assertEqual(code, 2)
        self.assertIn("--dequantize is for MLX runs", err)


class CompareTest(unittest.TestCase):

    def test_an_export_that_loses_items_one_way_is_caught(self):
        ids = ["i%03d" % n for n in range(400)]
        run = {i: 1 for i in ids}
        exported = dict(run, **{i: 0 for i in ids[:8]})
        texts = {i: "x" for i in ids}
        changed = dict(texts, **{i: "y" for i in ids[:11]})
        result = export.compare(run, exported, texts, changed)
        self.assertEqual((result["better_in_run"], result["better_in_export"],
                          result["identical_answers"], result["answers_compared"]),
                         (8, 0, 389, 400))
        self.assertEqual(result["p"], 2 / 2 ** 8)  # exact McNemar: 8 against 0
        self.assertTrue(result["differs"])
        self.assertIn("differs from the run beyond the noise", export.render(dict(
            result, run="r4", engine="mlx", model="out/model", dequantized=False)))

    def test_changes_both_ways_are_noise(self):
        run = {"a": 1, "b": 0, "c": 1, "d": 0}
        result = export.compare(run, {"a": 0, "b": 1, "c": 1, "d": 0}, {}, {})
        self.assertEqual((result["better_in_run"], result["better_in_export"], result["p"],
                          result["differs"], result["answers_compared"]), (1, 1, 1.0, False, 0))

    def test_continuous_scores_use_the_sign_flip_test(self):
        run = {"i%02d" % n: 0.9 for n in range(30)}
        result = export.compare(run, {i: 0.2 for i in run}, {}, {})
        self.assertEqual(result["test"], "paired sign-flip permutation")
        self.assertTrue(result["differs"])


@unittest.skipUnless(engine.available("mlx") and LIVE_MLX,
                     "needs mlx-lm and TUNE_VERDICT_MLX_MODEL set to a local MLX model")
class LiveMLXExportTest(Folders):

    def test_a_trained_run_exports_and_is_compared(self):
        run_dir = self.dir / "run"
        engine.run(LIVE_MLX, EVAL, run_dir, data=DATES, max_tokens=16,
                   knobs={"iters": 20, "rank": 4, "batch_size": 4, "steps_per_eval": 20})
        for flags in ((), ("--dequantize",)):
            with self.subTest(flags):
                out = self.dir / ("export" + "".join(flags))
                code, text, err = call("export", str(run_dir), "--eval", EVAL, "--out", str(out),
                                       *flags)
                result = json.loads((out / "export.json").read_text())
                self.assertEqual(code, 1 if result["differs"] else 0, err)
                self.assertEqual(result["items"], len(eval_ids()))
                self.assertEqual(result["dequantized"], bool(flags))
                self.assertTrue((out / "model" / "config.json").is_file())
                self.assertTrue((out / "score" / "run.json").is_file())
                self.assertIn("Identical answers: %d of %d." % (
                    result["identical_answers"], result["answers_compared"]), text)


@unittest.skipUnless(engine.available("torch") and LIVE_TORCH,
                     "needs the PyTorch engine and TUNE_VERDICT_TORCH_MODEL")
class LiveTorchExportTest(Folders):

    def test_a_trained_run_merges_into_safetensors_and_is_compared(self):
        run_dir = self.dir / "run"
        engine.run(LIVE_TORCH, EVAL, run_dir, data=DATES, max_tokens=16, engine_name="torch",
                   knobs={"iters": 10, "rank": 4, "batch_size": 4, "steps_per_eval": 10,
                          "mask_prompt": True})
        out = self.dir / "export"
        code, _, err = call("export", str(run_dir), "--eval", EVAL, "--out", str(out))
        result = json.loads((out / "export.json").read_text())
        self.assertEqual(code, 1 if result["differs"] else 0, err)
        names = os.listdir(out / "model")
        self.assertIn("model.safetensors", names)
        self.assertNotIn("adapter_config.json", names)
        self.assertEqual((result["engine"], result["items"]), ("torch", len(eval_ids())))


if __name__ == "__main__":
    unittest.main()
