# SPDX-License-Identifier: Apache-2.0
"""What a worker reports while it runs: JSON-lines events, TensorBoard scalars and the alarm."""
import json

from . import alarm, tensorboard


class Reporter:
    """Writes events to EVENTS; after start_training, also loss scalars, and checks each loss."""

    def __init__(self, events):
        self.handle = open(events, "w", encoding="utf-8")
        self.board = self.watch = None

    def emit(self, obj):
        self.handle.write(json.dumps(obj) + "\n")
        self.handle.flush()

    def start_training(self, folder, stop_above):
        self.board = tensorboard.Writer(folder)
        self.watch = alarm.Watch(stop_above)

    def train(self, info):
        """A training loss report with "iteration" and "train_loss": the reason to stop, or None."""
        self.emit({"event": "train", **info})
        step = info["iteration"]
        self.board.scalar("loss/train", info["train_loss"], step)
        for key in ("learning_rate", "tokens_per_second"):
            if key in info:
                self.board.scalar("train/" + key, info[key], step)
        if "peak_memory" in info:
            self.board.scalar("train/peak_memory_gb", info["peak_memory"], step)
        return self._check("training", info["train_loss"], step)

    def val(self, info):
        """A validation loss report with "iteration" and "val_loss": the reason to stop, or None."""
        self.emit({"event": "val", **info})
        self.board.scalar("loss/val", info["val_loss"], info["iteration"])
        return self._check("validation", info["val_loss"], info["iteration"])

    def _check(self, kind, loss, step):
        reason = self.watch.loss(kind, loss)
        if reason:
            self.emit({"event": "stopped", "iteration": step, "reason": reason})
        return reason

    def close(self):
        if self.board:
            self.board.close()
        self.handle.close()
