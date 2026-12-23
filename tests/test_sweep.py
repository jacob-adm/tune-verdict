# SPDX-License-Identifier: Apache-2.0
"""Sweeps: the knob grid, TensorBoard event files, the blow-up alarm, and live sweeps with MLX."""
import contextlib
import glob
import importlib.util
import io
import json
import os
import shutil
import struct
import tempfile
import unittest

try:
    from fixtures import ROOT, call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call
from tune_verdict import alarm, engine, sweep, tensorboard

DATES = os.path.join(ROOT, "tests", "data", "dates")
EVAL = os.path.join(DATES, "eval.jsonl")
RECORDED = os.path.join(ROOT, "tests", "data", "mlx-run")
LIVE_MODEL = os.environ.get("TUNE_VERDICT_MLX_MODEL")
HAS_TENSORBOARD = importlib.util.find_spec("tensorboard") is not None


def events(name):
    with open(os.path.join(RECORDED, name, "events.jsonl"), encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def replay(rows, factor=alarm.STOP_ABOVE):
    """Feed recorded loss reports to the alarm as the worker does: (iteration, reason) or None."""
    watch = alarm.Watch(factor)
    for row in rows:
        if row["event"] in ("train", "val"):
            kind = "training" if row["event"] == "train" else "validation"
            reason = watch.loss(kind, row["train_loss" if kind == "training" else "val_loss"])
            if reason:
                return row["iteration"], reason
    return None


class Scratch(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="tune-verdict-sweep-")
        self.addCleanup(shutil.rmtree, self.dir, True)


class AlarmTest(unittest.TestCase):

    def test_study_blow_ups_are_stopped(self):
        # The first study's two learning rate 1e-3 runs: validation loss 5.660 before training,
        # training loss 16.628 and 12.395 at the first report; both later scored 0%.
        for first in (16.628, 12.395):
            rows = [{"event": "val", "iteration": 0, "val_loss": 5.660},
                    {"event": "train", "iteration": 50, "train_loss": first}]
            self.assertEqual(replay(rows)[0], 50)

    def test_recorded_blow_up_stops_at_its_first_report(self):
        iteration, reason = replay(events("stopped"))
        self.assertEqual(iteration, 10)
        self.assertEqual(reason, "training loss 16.565 is above 2 x the starting validation "
                                 "loss 5.686")
        recorded = [e for e in events("stopped") if e["event"] == "stopped"]
        self.assertEqual(recorded, [{"event": "stopped", "iteration": 10, "reason": reason}])

    def test_healthy_run_is_not_stopped(self):
        self.assertIsNone(replay(events("r4")))

    def test_not_finite_stops_even_when_off(self):
        self.assertIn("is nan", alarm.check("training", float("nan"), 5.0, 0))
        self.assertIn("is inf", alarm.check("validation", float("inf"), None, 2))
        self.assertIsNone(alarm.check("training", 100.0, 5.0, 0))


class TensorBoardTest(Scratch):

    def write(self):
        writer = tensorboard.Writer(self.dir)
        for step, value in ((0, 5.71), (9, 0.968), (19, 0.5)):
            writer.scalar("loss/val", value, step)
        writer.scalar("loss/train", 0.41, 29)
        writer.close()
        return writer.path

    def test_crc32c_known_answers(self):
        self.assertEqual(tensorboard.crc32c(b"123456789"), 0xE3069283)
        self.assertEqual(tensorboard.crc32c(bytes(32)), 0x8A9136AA)

    def test_records_are_framed_and_checksummed(self):
        with open(self.write(), "rb") as handle:
            data = handle.read()
        count = 0
        while data:
            length, = struct.unpack("<Q", data[:8])
            self.assertEqual(struct.unpack("<I", data[8:12])[0], tensorboard.masked_crc(data[:8]))
            body = data[12:12 + length]
            self.assertEqual(struct.unpack("<I", data[12 + length:16 + length])[0],
                             tensorboard.masked_crc(body))
            data, count = data[16 + length:], count + 1
        self.assertEqual(count, 5)  # the file version, then four scalars

    @unittest.skipUnless(HAS_TENSORBOARD, "needs the tensorboard package")
    def test_tensorboard_reads_the_scalars(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        path = self.write()
        board = EventAccumulator(self.dir)
        board.Reload()
        self.assertEqual(sorted(board.Tags()["scalars"]), ["loss/train", "loss/val"])
        self.assertEqual([(e.step, round(e.value, 3)) for e in board.Scalars("loss/val")],
                         [(0, 5.71), (9, 0.968), (19, 0.5)])
        # TensorBoard checks the checksums: a damaged record is dropped.
        with open(path, "r+b") as handle:
            handle.seek(-6, os.SEEK_END)
            byte = handle.read(1)
            handle.seek(-6, os.SEEK_END)
            handle.write(bytes([byte[0] ^ 0xFF]))
        board = EventAccumulator(self.dir)
        board.Reload()
        self.assertNotIn("loss/train", board.Tags()["scalars"])


class GridTest(Scratch):

    def test_runs_are_named_after_the_knobs_that_vary(self):
        named = sweep.grid({"rank": [4, 8], "learning_rate": [1e-4, 3e-4], "iters": [30]})
        self.assertEqual([n for n, _ in named],
                         ["r4-lr0.0001", "r4-lr0.0003", "r8-lr0.0001", "r8-lr0.0003"])
        self.assertEqual(named[3][1], {"rank": 8, "learning_rate": 3e-4, "iters": 30})
        self.assertEqual(sweep.grid({"rank": [4]})[0][0], "r4-a8-lr0.0001-i1000")

    def test_refused_before_any_work(self):
        out = os.path.join(self.dir, "out")
        base = ["sweep", "--model", "m", "--data", DATES, "--eval", EVAL, "--out", out]
        for extra, words in ((["--rank", "4,4"], "--rank: 4 is given twice"),
                             (["--learning-rate", "1e-4,2"], "--learning-rate must be"),
                             (["--optimizer", "adam,lion"], "--optimizer must be one of")):
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as caught:
                call(*base, *extra)
            self.assertEqual(caught.exception.code, 2)
            self.assertIn(words, err.getvalue())
        rates = ",".join("%de-5" % n for n in range(1, 15))
        code, stdout, err = call(*base, "--rank", "1,2,3,4,5", "--learning-rate", rates)
        self.assertEqual((code, stdout), (2, ""))
        self.assertIn("70 combinations; a sweep runs at most 64", err)
        self.assertFalse(os.path.exists(out))


@unittest.skipUnless(engine.available("mlx") and LIVE_MODEL,
                     "needs mlx-lm and TUNE_VERDICT_MLX_MODEL set to a local MLX model")
class LiveSweepTest(Scratch):

    def sweep(self, *knobs):
        out = os.path.join(self.dir, "out")
        code, stdout, err = call("sweep", "--model", LIVE_MODEL, "--data", DATES, "--eval", EVAL,
                                 "--out", out, "--json", *knobs)
        self.assertEqual(stdout and json.loads(stdout)["format"], "tune-verdict-sweep/1", err)
        with open(os.path.join(out, "sweep.json"), encoding="utf-8") as handle:
            return code, json.load(handle), out, err

    def test_grid_of_four(self):
        code, result, out, err = self.sweep("--rank", "4,8", "--learning-rate", "1e-4,3e-4",
                                            "--iters", "30", "--steps-per-eval", "10")
        self.assertEqual([r["status"] for r in result["runs"]], ["done"] * 4)
        self.assertEqual(sorted(t["run"] for t in result["verdict"]["runs"]),
                         ["r4-lr0.0001", "r4-lr0.0003", "r8-lr0.0001", "r8-lr0.0003"])
        self.assertEqual(result["verdict"]["base"]["run"], "base")
        self.assertEqual(code, 0 if result["verdict"]["supported"] else 1)
        self.assertIn("[4/4] r8-lr0.0003", err)
        for row in result["runs"]:
            found = glob.glob(os.path.join(out, row["folder"], "events.out.tfevents.*"))
            self.assertEqual(len(found), 1)

    def test_blow_up_is_stopped_and_left_out(self):
        code, result, out, _ = self.sweep("--rank", "4", "--lora-alpha", "80", "--batch-size", "8",
                                          "--learning-rate", "1e-4,1e-3", "--iters", "60",
                                          "--steps-per-eval", "20")
        done, stopped = result["runs"]
        self.assertEqual((done["status"], stopped["status"]), ("done", "stopped"))
        self.assertIn("above 2 x the starting validation loss", stopped["reason"])
        self.assertLess(stopped["iteration"], 60)
        self.assertFalse(os.path.exists(os.path.join(out, stopped["folder"], "run.json")))
        self.assertEqual([t["run"] for t in result["verdict"]["runs"]], [done["run"]])

    def test_stopped_seeds_count_in_their_setting(self):
        code, result, out, _ = self.sweep("--rank", "4", "--lora-alpha", "80", "--batch-size", "8",
                                          "--learning-rate", "1e-4,1e-3", "--seed", "0,1",
                                          "--iters", "60", "--steps-per-eval", "20")
        stopped = sorted(r["run"] for r in result["runs"] if r["status"] == "stopped")
        self.assertIn("lr0.001-seed0", stopped)
        rows = result["verdict"]["settings"]["rows"]
        self.assertEqual(sorted(h["run"] for t in rows for h in t["stopped"]), stopped)
        blown = next(t for t in rows if t["knobs"] == {"learning_rate": 0.001})
        counted = [s for s in [t["score"] for t in result["verdict"]["runs"]
                               if t["run"] in blown["runs"]]] + [0.0] * len(blown["stopped"])
        self.assertAlmostEqual(blown["score"], sum(counted) / len(counted))
        self.assertIn("count in their settings as runs that got every item wrong",
                      result["verdict"]["settings"]["notes"][0])

    def test_run_exits_1_when_stopped(self):
        out = os.path.join(self.dir, "one")
        code, stdout, _ = call("run", "--model", LIVE_MODEL, "--data", DATES, "--eval", EVAL,
                               "--out", out, "--rank", "4", "--lora-alpha", "80",
                               "--batch-size", "8", "--learning-rate", "1e-3", "--iters", "60")
        self.assertEqual(code, 1)
        self.assertIn("stopped at iteration", stdout)
        self.assertFalse(os.path.exists(os.path.join(out, "run.json")))


if __name__ == "__main__":
    unittest.main()
