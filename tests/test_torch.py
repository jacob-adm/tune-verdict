# SPDX-License-Identifier: Apache-2.0
"""The PyTorch engine: knob settings, data rows, engine choice, recorded runs, live runs."""
import json
import os
import shutil
import tempfile
import unittest

try:
    from fixtures import ROOT, call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call
from tune_verdict import alarm, engine, evalset, torch_worker

DATES = os.path.join(ROOT, "tests", "data", "dates")
EVAL = os.path.join(DATES, "eval.jsonl")
# Real runs on Linux, CPU, SmolLM2-135M-Instruct: rank 8, learning rate 1e-3, --mask-prompt,
# 60 iterations (done); learning rate 1e-1, reports every 5 steps (stopped).
RECORDED = os.path.join(ROOT, "tests", "data", "torch-run")
LIVE_MODEL = os.environ.get("TUNE_VERDICT_TORCH_MODEL")


def lines(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class SettingsTest(unittest.TestCase):

    def test_knobs_become_trainer_and_lora_settings(self):
        knobs = engine.resolve({"rank": 8, "layers": 2, "mask_prompt": True,
                                "grad_checkpoint": True, "iters": 60})
        sft, lora = torch_worker.settings(knobs, 30, {"q_proj", "v_proj", "down_proj"})
        self.assertEqual((sft["optim"], sft["weight_decay"]), ("adamw_torch", 0.0))
        self.assertEqual((sft["lr_scheduler_type"], sft["warmup_steps"]), ("constant", 0))
        self.assertEqual((sft["max_steps"], sft["completion_only_loss"]), (60, True))
        self.assertTrue(sft["activation_checkpointing"])
        self.assertEqual((lora["r"], lora["lora_alpha"], lora["use_dora"]), (8, 16.0, False))
        self.assertEqual(lora["layers_to_transform"], [28, 29])
        self.assertEqual(lora["target_modules"], ["down_proj", "q_proj", "v_proj"])

    def test_all_layers_dora_full_and_adamw(self):
        knobs = engine.resolve({"layers": -1, "fine_tune_type": "dora", "optimizer": "adamw"})
        sft, lora = torch_worker.settings(knobs, 30, {"q_proj"})
        self.assertEqual((lora["target_modules"], lora["use_dora"]), ("all-linear", True))
        self.assertNotIn("layers_to_transform", lora)
        self.assertEqual(sft["weight_decay"], 0.01)
        knobs = engine.resolve({"layers": 40, "fine_tune_type": "full"})
        self.assertIsNone(torch_worker.settings(knobs, 30, {"q_proj"})[1])

    def test_full_fine_tuning_trains_the_last_layers(self):
        self.assertTrue(torch_worker.trains("model.layers.29.mlp.up_proj.weight", 2, 30))
        self.assertFalse(torch_worker.trains("model.layers.27.mlp.up_proj.weight", 2, 30))
        self.assertFalse(torch_worker.trains("model.embed_tokens.weight", -1, 30))
        self.assertTrue(torch_worker.trains("model.layers.0.self_attn.q_proj.weight", -1, 30))

    def test_data_rows(self):
        chat = {"messages": [{"role": "user", "content": "q"},
                             {"role": "assistant", "content": "a"}]}
        self.assertEqual(torch_worker.example(chat),
                         {"prompt": chat["messages"][:1], "completion": chat["messages"][1:]})
        open_chat = {"messages": [{"role": "user", "content": "q"}]}
        self.assertEqual(torch_worker.example(open_chat), open_chat)
        self.assertEqual(torch_worker.example({"prompt": "q", "completion": "a"}),
                         {"prompt": "q", "completion": "a"})
        self.assertEqual(torch_worker.example({"text": "t"}), {"text": "t"})


class ChoiceTest(unittest.TestCase):

    def test_knobs_an_engine_cannot_do(self):
        with self.assertRaises(engine.EngineError) as caught:
            engine.check_knobs("torch", engine.resolve({"optimizer": "muon"}))
        self.assertIn("--optimizer muon is not available with the torch engine",
                      str(caught.exception))
        engine.check_knobs("mlx", engine.resolve({"optimizer": "muon"}))

    def test_auto_picks_mlx_then_torch(self):
        if engine.available("mlx"):
            self.assertEqual(engine.choose("auto"), "mlx")
        elif engine.available("torch"):
            self.assertEqual(engine.choose("auto"), "torch")
        else:
            with self.assertRaises(engine.EngineError) as caught:
                engine.choose("auto")
            self.assertIn("'tune-verdict[mlx]'", str(caught.exception))
            self.assertIn("'tune-verdict[torch]'", str(caught.exception))

    @unittest.skipIf(engine.available("torch"), "the torch engine is installed here")
    def test_missing_torch_is_named(self):
        out = tempfile.mkdtemp(prefix="tune-verdict-torch-")
        self.addCleanup(shutil.rmtree, out, True)
        code, stdout, err = call("run", "--engine", "torch", "--model", "m", "--eval", EVAL,
                                 "--base", "--out", os.path.join(out, "o"))
        self.assertEqual((code, stdout), (2, ""))
        self.assertIn("the torch engine needs torch", err)
        self.assertIn("pip install 'tune-verdict[torch]'", err)
        self.assertFalse(os.path.exists(os.path.join(out, "o")))


class RecordedTorchRunTest(unittest.TestCase):

    def test_run_file_from_a_torch_run(self):
        folder = os.path.join(RECORDED, "done")
        outputs = {r["id"]: r["output"] for r in lines(os.path.join(folder, "outputs.jsonl"))}
        knobs = engine.resolve({"rank": 8, "learning_rate": 1e-3, "iters": 60, "mask_prompt": True})
        events = lines(os.path.join(folder, "events.jsonl"))
        run = engine.assemble(evalset.load(EVAL), outputs, events, knobs, False, None, "exact",
                              "model", 1.0)
        self.assertEqual((run["engine"]["name"], run["engine"]["device"]), ("torch", "cpu"))
        self.assertEqual(run["engine"]["peft"], "0.22.0")
        self.assertEqual(sum(run["scores"].values()), 22)
        self.assertEqual(run["cost"], 1302528)
        self.assertEqual(run["run"], "r8-a16-lr0.001-i60")

    def test_recorded_blow_up(self):
        rows = lines(os.path.join(RECORDED, "stopped", "events.jsonl"))
        watch = alarm.Watch()
        reasons = [watch.loss("training" if r["event"] == "train" else "validation",
                              r["train_loss" if r["event"] == "train" else "val_loss"])
                   for r in rows if r["event"] in ("train", "val")]
        self.assertEqual(reasons[0], None)
        self.assertIn("training loss 16.776 is above 2 x the starting validation loss 0.443",
                      reasons[1])
        self.assertEqual([r["event"] for r in rows], ["start", "val", "train", "stopped"])


@unittest.skipUnless(engine.available("torch") and LIVE_MODEL,
                     "needs torch, transformers, peft, trl and datasets, and "
                     "TUNE_VERDICT_TORCH_MODEL set to a local Hugging Face model")
class LiveTorchTest(unittest.TestCase):

    QUICK = ["--engine", "torch", "--mask-prompt", "--max-tokens", "16"]

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="tune-verdict-torch-")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def run_cli(self, *args):
        return call(*args[:1], "--model", LIVE_MODEL, "--eval", EVAL, *self.QUICK, *args[1:])

    def test_train_score_and_judge(self):
        base, run = os.path.join(self.dir, "base"), os.path.join(self.dir, "r4")
        code, _, err = self.run_cli("run", "--base", "--out", base)
        self.assertEqual(code, 0, err)
        code, _, err = self.run_cli("run", "--data", DATES, "--out", run, "--rank", "4",
                                    "--lora-alpha", "8", "--iters", "30",
                                    "--learning-rate", "1e-3", "--steps-per-eval", "10")
        self.assertEqual(code, 0, err)
        record = json.load(open(os.path.join(run, "run.json"), encoding="utf-8"))
        self.assertEqual((record["engine"]["name"], len(record["scores"])), ("torch", 24))
        self.assertGreater(record["cost"], 0)
        self.assertTrue(os.path.isfile(os.path.join(run, "adapter", "adapter_model.safetensors")))
        self.assertTrue([f for f in os.listdir(run) if f.startswith("events.out.tfevents.")])
        code, _, err = call("verdict", "--base", os.path.join(base, "run.json"),
                            os.path.join(run, "run.json"))
        self.assertIn(code, (0, 1), err)

    def test_same_seed_repeats(self):
        found = []
        for name in ("a", "b"):
            out = os.path.join(self.dir, name)
            code, _, err = self.run_cli("run", "--data", DATES, "--out", out,
                                        "--learning-rate", "1e-3", "--iters", "10",
                                        "--steps-per-eval", "5")
            self.assertEqual(code, 0, err)
            with open(os.path.join(out, "outputs.jsonl"), encoding="utf-8") as handle:
                outputs = handle.read()
            losses = [e["val_loss"] for e in lines(os.path.join(out, "events.jsonl"))
                      if e["event"] == "val"]
            found.append((outputs, losses))
        self.assertEqual(found[0], found[1])

    def test_sweep_stops_a_blow_up(self):
        out = os.path.join(self.dir, "sweep")
        code, stdout, err = self.run_cli("sweep", "--data", DATES, "--out", out, "--json",
                                         "--learning-rate", "1e-3,1e-1", "--iters", "20",
                                         "--steps-per-eval", "5", "--steps-per-report", "5")
        result = json.loads(stdout)
        done, stopped = result["runs"]
        self.assertEqual((done["status"], stopped["status"]), ("done", "stopped"), err)
        self.assertIn("above 2 x the starting validation loss", stopped["reason"])
        self.assertEqual([t["run"] for t in result["verdict"]["runs"]], [done["run"]])
        self.assertEqual(code, 0 if result["verdict"]["supported"] else 1)

    def test_muon_is_refused(self):
        out = os.path.join(self.dir, "muon")
        code, stdout, err = self.run_cli("run", "--data", DATES, "--out", out,
                                         "--optimizer", "muon")
        self.assertEqual((code, stdout), (2, ""))
        self.assertIn("--optimizer muon is not available with the torch engine", err)
        self.assertFalse(os.path.exists(out))

    def test_pickle_weights_are_not_loaded(self):
        import torch
        from transformers import AutoModelForCausalLM
        model = os.path.join(self.dir, "pickled")
        os.mkdir(model)
        for name in os.listdir(LIVE_MODEL):
            if name.endswith(".json") or name in ("merges.txt",):
                shutil.copy(os.path.join(LIVE_MODEL, name), model)
        torch.save(AutoModelForCausalLM.from_pretrained(LIVE_MODEL).state_dict(),
                   os.path.join(model, "pytorch_model.bin"))
        out = os.path.join(self.dir, "pickled-run")
        code, _, err = call("run", "--model", model, "--eval", EVAL, "--engine", "torch",
                            "--out", out, "--base")
        self.assertEqual(code, 2, err)
        with open(os.path.join(out, "train.log"), encoding="utf-8") as handle:
            self.assertIn("model.safetensors", handle.read())


if __name__ == "__main__":
    unittest.main()
