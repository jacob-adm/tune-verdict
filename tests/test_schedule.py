# SPDX-License-Identifier: Apache-2.0
"""--lr-schedule, --warmup and --grad-accumulation: what each engine is given, how steps are
counted, and the values refused before any work."""
import contextlib
import io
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
from tune_verdict import engine, mcp, mlx_worker, sweep, torch_worker

DATES = os.path.join(ROOT, "tests", "data", "dates")
EVAL = os.path.join(DATES, "eval.jsonl")


def mlx(**knobs):
    return engine.mlx_config(engine.resolve(dict(knobs, iters=knobs.get("iters", 100))),
                             "m", "d", "a")


def torch(**knobs):
    return torch_worker.settings(engine.resolve(dict(knobs, iters=knobs.get("iters", 100))),
                                 30, {"q_proj"})[0]


class ScheduleTest(unittest.TestCase):

    def test_the_defaults_keep_a_constant_rate(self):
        cfg = mlx()
        self.assertNotIn("lr_schedule", cfg)
        self.assertEqual((cfg["iters"], cfg["grad_accumulation_steps"]), (100, 1))
        sft = torch()
        self.assertEqual((sft["lr_scheduler_type"], sft["warmup_steps"],
                          sft["gradient_accumulation_steps"]), ("constant", 0, 1))

    def test_mlx_warms_up_then_follows_the_schedule(self):
        for schedule, name, arguments in (("cosine", "cosine_decay", [3e-4, 80, 0.0]),
                                          ("linear", "linear_schedule", [3e-4, 0.0, 80]),
                                          ("constant", "linear_schedule", [3e-4, 3e-4, 1])):
            with self.subTest(schedule):
                cfg = mlx(lr_schedule=schedule, warmup=20, learning_rate=3e-4)
                self.assertEqual(cfg["lr_schedule"], {"name": name, "arguments": arguments,
                                                      "warmup": 20, "warmup_init": 0.0})
        self.assertEqual(mlx(lr_schedule="cosine")["lr_schedule"]["warmup"], 0)

    def test_pytorch_gets_the_transformers_schedule(self):
        for schedule, warmup, want in (("cosine", 20, "cosine"), ("linear", 0, "linear"),
                                       ("constant", 20, "constant_with_warmup"),
                                       ("constant", 0, "constant")):
            with self.subTest((schedule, warmup)):
                sft = torch(lr_schedule=schedule, warmup=warmup)
                self.assertEqual((sft["lr_scheduler_type"], sft["warmup_steps"]), (want, warmup))

    def test_the_run_file_records_the_knobs(self):
        record = engine.knob_record(engine.resolve({"lr_schedule": "cosine", "warmup": 5,
                                                    "grad_accumulation": 4}))
        self.assertEqual((record["lr_schedule"], record["warmup"], record["grad_accumulation"]),
                         ("cosine", 5, 4))


class AccumulationTest(unittest.TestCase):

    def test_mlx_counts_batches_so_its_steps_are_multiplied(self):
        cfg = mlx(grad_accumulation=4, iters=50, steps_per_eval=25, steps_per_report=5,
                  lr_schedule="cosine", warmup=10)
        self.assertEqual((cfg["iters"], cfg["steps_per_eval"], cfg["steps_per_report"],
                          cfg["save_every"], cfg["grad_accumulation_steps"]),
                         (200, 100, 20, 201, 4))
        self.assertEqual(cfg["lr_schedule"]["arguments"][1], 40)  # optimizer steps after warmup

    def test_pytorch_counts_optimizer_steps(self):
        sft = torch(grad_accumulation=4, iters=50, steps_per_eval=25, steps_per_report=5)
        self.assertEqual((sft["max_steps"], sft["eval_steps"], sft["logging_steps"],
                          sft["gradient_accumulation_steps"]), (50, 25, 5, 4))

    def test_mlx_reports_are_numbered_in_optimizer_steps(self):
        # training reports come after a batch that is a multiple of the accumulation
        for batch, step in ((4, 1), (20, 5), (200, 50)):
            self.assertEqual(mlx_worker.steps({"iteration": batch, "train_loss": 1.0}, 4),
                             {"iteration": step, "train_loss": 1.0})
        self.assertEqual(mlx_worker.steps({"iteration": 7}, 1), {"iteration": 7})

    def test_mlx_validation_is_numbered_by_the_steps_done(self):
        # mlx-lm gives a validation report the batches done before it (iteration it - 1)
        for done, per, step in ((0, 2, 0), (19, 2, 9), (39, 2, 19), (7, 4, 1), (99, 4, 24)):
            self.assertEqual(mlx_worker.steps({"iteration": done, "val_loss": 1.0}, per),
                             {"iteration": step, "val_loss": 1.0})


class RefusedTest(unittest.TestCase):

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="tune-verdict-schedule-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.out = str(self.dir / "out")

    def test_warmup_at_or_above_iters_before_any_work(self):
        for argv in (("run", "--model", "m", "--data", DATES, "--warmup", "30", "--iters", "30"),
                     ("sweep", "--model", "m", "--data", DATES, "--warmup", "0,40",
                      "--iters", "40")):
            with self.subTest(argv[0]):
                code, _, err = call(*argv, "--eval", EVAL, "--out", self.out)
                self.assertEqual(code, 2)
                self.assertIn("--warmup %s must be less than --iters %s" % (argv[-1], argv[-1]),
                              err)
                self.assertFalse(os.path.exists(self.out))

    def test_unknown_schedule_and_no_accumulation(self):
        for extra, words in ((["--lr-schedule", "step"], "--lr-schedule must be one of"),
                             (["--grad-accumulation", "0"], "--grad-accumulation must be")):
            for command in ("run", "sweep"):
                with self.subTest((command, extra[0])):
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
                        call(command, "--model", "m", "--data", DATES, "--eval", EVAL,
                             "--out", self.out, *extra)
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn(words, err.getvalue())

    def test_mcp_start_sweep(self):
        meta = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientCapabilities": {}}
        server = mcp.Server()
        listed = mcp.handle(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list",
                                     "params": {"_meta": meta}})["result"]["tools"]
        props = next(t for t in listed if t["name"] == "start_sweep")["inputSchema"]["properties"]
        self.assertEqual(props["lr_schedule"]["items"]["enum"], ["constant", "cosine", "linear"])
        self.assertEqual(props["grad_accumulation"]["items"]["type"], "integer")
        result = mcp.handle(server, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "start_sweep", "arguments": {
                "model": "m", "data": DATES, "eval": EVAL, "out": self.out,
                "warmup": [10], "iters": [10]}, "_meta": meta}})["result"]
        self.assertTrue(result["isError"])
        self.assertIn("--warmup 10 must be less than --iters 10", result["content"][0]["text"])
        self.assertEqual(server.sweeps, {})


class SweepNameTest(unittest.TestCase):

    def test_runs_are_named_by_the_values_that_vary(self):
        named = sweep.grid({"lr_schedule": ["constant", "cosine"], "warmup": [0, 10],
                            "grad_accumulation": [1, 4]})
        self.assertEqual([n for n, _ in named][:3],
                         ["constant-w0-ga1", "constant-w0-ga4", "constant-w10-ga1"])
        self.assertEqual(named[-1], ("cosine-w10-ga4", {"lr_schedule": "cosine", "warmup": 10,
                                                        "grad_accumulation": 4}))


if __name__ == "__main__":
    unittest.main()
