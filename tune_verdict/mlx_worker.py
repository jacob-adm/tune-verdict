# SPDX-License-Identifier: Apache-2.0
"""Worker for the MLX engine, run as `python -m tune_verdict.mlx_worker JOB.json`.

Needs mlx-lm. Trains when the job asks, then writes one output per eval item. Events go to a
JSON-lines file, because mlx-lm prints its own progress to standard output."""
import json
import platform
import sys
import types
from importlib import metadata

from tune_verdict.report import Reporter


class Stop(Exception):
    """Raised from the training callback to end training early."""


def _plain(info):
    out = {}
    for key, value in info.items():
        if isinstance(value, (bool, int, float)):
            out[key] = value
        elif hasattr(value, "item"):
            out[key] = value.item()
        else:
            out[key] = str(value)
    return out


def steps(info, per):
    """A report with its step number counted in optimizer steps done: mlx-lm counts batches, PER
    of them to a step. A training report comes after its batch (always a multiple of PER here);
    a validation report gives the batches done before it, so rounding down is the steps done."""
    if per > 1 and isinstance(info.get("iteration"), int):
        info = dict(info, iteration=info["iteration"] // per)
    return info


def main(job_path):
    with open(job_path, encoding="utf-8") as handle:
        job = json.load(handle)
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm import generate, load, lora
    from mlx_lm.tuner.trainer import TrainingCallback

    report = Reporter(job["events"])
    report.emit({"event": "start", "engine": "mlx", "device": str(mx.default_device()),
                 "versions": {"mlx": metadata.version("mlx"), "mlx-lm": metadata.version("mlx-lm"),
                              "python": platform.python_version()}})
    if job["train"]:
        report.start_training(job["tensorboard"], job["stop_above"])
        args = dict(lora.CONFIG_DEFAULTS)
        args.update(job["mlx"])
        args = types.SimpleNamespace(**args)
        model, tokenizer = load(args.model)
        train_set, valid_set, _ = lora.load_dataset(args, tokenizer)

        class Report(TrainingCallback):
            def on_train_loss_report(self, train_info):
                if report.train(steps(_plain(train_info), args.grad_accumulation_steps)):
                    raise Stop()

            def on_val_loss_report(self, val_info):
                if report.val(steps(_plain(val_info), args.grad_accumulation_steps)):
                    raise Stop()

        # mlx-lm's train_model seeds MLX (the adapter's starting weights); the batch order comes
        # from numpy, which mlx-lm's own run() seeds first. Seed both, or --seed does not hold.
        np.random.seed(args.seed)
        try:
            lora.train_model(args, model, train_set, valid_set, Report())
        except Stop:
            report.close()
            return
        trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
        report.emit({"event": "trainable", "parameters": int(trainable)})
        del model
    model, tokenizer = load(job["model"], adapter_path=job.get("adapter_path"))
    with open(job["outputs"], "w", encoding="utf-8") as out:
        for item in job["eval"]:
            if "messages" in item:
                prompt = tokenizer.apply_chat_template(item["messages"], add_generation_prompt=True)
            else:
                prompt = item["prompt"]
            text = generate(model, tokenizer, prompt=prompt, max_tokens=job["max_tokens"],
                            verbose=False)
            out.write(json.dumps({"id": item["id"], "output": text}) + "\n")
    report.emit({"event": "done"})
    report.close()


if __name__ == "__main__":
    main(sys.argv[1])
