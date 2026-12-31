# SPDX-License-Identifier: Apache-2.0
"""The engines: train one run in a worker process (MLX or PyTorch), then score the eval set."""
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import alarm, datacheck, evalset
from .verdict import RUN_FORMAT


def write_json(path, obj):
    """Write OBJ to PATH as JSON, so that PATH is either complete or as it was before.

    The text goes to a hidden file in the same folder first and is renamed into place, so Ctrl-C
    or a crash never leaves half a file for the board, a verdict or a later run to read.
    """
    path = Path(path)
    temp = path.with_name(".%s.%d.tmp" % (path.name, os.getpid()))
    try:
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(obj, handle, indent=1)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        for left in range(50, -1, -1):
            try:
                os.replace(temp, path)
                break
            except PermissionError:
                # Windows refuses while another program, such as the board, reads the old file.
                if os.name != "nt" or not left:
                    raise
                time.sleep(0.1)
    finally:
        if temp.exists():
            temp.unlink()

# mlx-lm's defaults, except alpha (2 x rank when not given) and the learning rate (1e-4;
# mlx-lm's 1e-5 is low for LoRA). MLX's scale multiplies the adapter output: scale = alpha / rank.
KNOBS = {"rank": 8, "lora_alpha": None, "dropout": 0.0, "learning_rate": 1e-4, "iters": 1000,
         "batch_size": 4, "layers": 16, "max_seq_length": 2048, "fine_tune_type": "lora",
         "optimizer": "adam", "lr_schedule": "constant", "warmup": 0, "grad_accumulation": 1,
         "mask_prompt": False, "grad_checkpoint": False, "seed": 0,
         "steps_per_eval": 200, "steps_per_report": 10}
SCHEDULES = ("constant", "cosine", "linear")
# name: (worker module, modules it needs, install line, knob values it cannot do)
ENGINES = {
    "mlx": ("tune_verdict.mlx_worker", ("mlx_lm",),
            "python3 -m pip install 'tune-verdict[mlx]'", {}),
    "torch": ("tune_verdict.torch_worker", ("torch", "transformers", "peft", "trl", "datasets"),
              "python3 -m pip install 'tune-verdict[torch]'", {"optimizer": ("muon",)}),
}
INSTALL = ("no engine is installed: on Apple Silicon %s; for PyTorch %s"
           % (ENGINES["mlx"][2], ENGINES["torch"][2]))


class EngineError(ValueError):
    """A run that cannot start or did not finish, with the reason."""


class Stopped(Exception):
    """A run the blow-up alarm stopped; it was not scored."""

    def __init__(self, iteration, reason):
        Exception.__init__(self, "stopped at iteration %s: %s" % (iteration, reason))
        self.iteration, self.reason = iteration, reason


def resolve(knobs=None):
    """KNOBS with the given settings; alpha defaults to 2 x rank."""
    knobs = dict(KNOBS, **(knobs or {}))
    if knobs["lora_alpha"] is None:
        knobs["lora_alpha"] = 2.0 * knobs["rank"]
    return knobs


def available(name="mlx"):
    return all(importlib.util.find_spec(module) is not None for module in ENGINES[name][1])


def choose(name="auto"):
    """The engine to use: NAME, or with auto MLX when mlx-lm is installed, else PyTorch."""
    if name == "auto":
        for candidate in ENGINES:
            if available(candidate):
                return candidate
        raise EngineError(INSTALL)
    if not available(name):
        raise EngineError("the %s engine needs %s: %s" % (name, ", ".join(ENGINES[name][1]),
                                                          ENGINES[name][2]))
    return name


def check_steps(knobs):
    """Refuse knob values no engine can do, before the engine is chosen."""
    if knobs["warmup"] >= knobs["iters"]:
        raise EngineError("--warmup %d must be less than --iters %d"
                          % (knobs["warmup"], knobs["iters"]))


def check_knobs(name, knobs):
    """Refuse knob values the engine cannot do, before any work."""
    for knob, values in ENGINES[name][3].items():
        if knobs.get(knob) in values:
            raise EngineError("--%s %s is not available with the %s engine"
                              % (knob.replace("_", "-"), knobs[knob], name))


def knob_record(knobs):
    """The knobs as a run file records them: the knobs that shape training, without the LoRA
    knobs for full fine-tuning, and with MLX's scale (alpha / rank) for LoRA and DoRA. A knob
    the given knobs lack is left out, so a stopped run's job.json gives the same record as its
    finished seeds' run files."""
    full = knobs.get("fine_tune_type") == "full"
    record = {k: knobs[k] for k in KNOBS
              if k in knobs and not (full and k in ("rank", "lora_alpha", "dropout"))}
    alpha, rank = record.get("lora_alpha"), record.get("rank")
    if not full and rank and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                 for v in (alpha, rank)):
        record["scale"] = alpha / rank
    return record


def run_name(knobs, base=False):
    if base:
        return "base"
    if knobs["fine_tune_type"] == "full":
        return "full-lr%g-i%d" % (knobs["learning_rate"], knobs["iters"])
    prefix = "dora-" if knobs["fine_tune_type"] == "dora" else ""
    return "%sr%d-a%g-lr%g-i%d" % (prefix, knobs["rank"], knobs["lora_alpha"],
                                   knobs["learning_rate"], knobs["iters"])


def mlx_config(knobs, model, data, adapter_path):
    """The mlx-lm training settings for these knobs.

    mlx-lm counts iters, steps_per_report and steps_per_eval in batches, and its schedule in
    optimizer steps; the knobs count optimizer steps, so with accumulation each is multiplied."""
    per = knobs["grad_accumulation"]
    cfg = {"model": model, "train": True, "data": str(data),
           "fine_tune_type": knobs["fine_tune_type"], "seed": knobs["seed"],
           "num_layers": knobs["layers"], "batch_size": knobs["batch_size"],
           "iters": knobs["iters"] * per, "learning_rate": knobs["learning_rate"],
           "max_seq_length": knobs["max_seq_length"], "mask_prompt": knobs["mask_prompt"],
           "grad_checkpoint": knobs["grad_checkpoint"], "optimizer": knobs["optimizer"],
           "grad_accumulation_steps": per,
           "steps_per_report": knobs["steps_per_report"] * per,
           "steps_per_eval": knobs["steps_per_eval"] * per, "val_batches": -1,
           "save_every": knobs["iters"] * per + 1, "adapter_path": str(adapter_path)}
    rate, warmup = knobs["learning_rate"], knobs["warmup"]
    after = knobs["iters"] - warmup
    if knobs["lr_schedule"] != "constant" or warmup:
        name, arguments = {"constant": ("linear_schedule", [rate, rate, 1]),
                           "linear": ("linear_schedule", [rate, 0.0, after]),
                           "cosine": ("cosine_decay", [rate, after, 0.0])}[knobs["lr_schedule"]]
        cfg["lr_schedule"] = {"name": name, "arguments": arguments, "warmup": warmup,
                              "warmup_init": 0.0}
    if knobs["fine_tune_type"] != "full":
        cfg["lora_parameters"] = {"rank": knobs["rank"],
                                  "scale": knobs["lora_alpha"] / knobs["rank"],
                                  "dropout": knobs["dropout"]}
    return cfg


def _events(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    except (OSError, ValueError):
        return []


def assemble(items, outputs, events, knobs, base, name, match, model, seconds):
    """The run file, from the eval items, the worker's outputs and its events."""
    scores = {i["id"]: evalset.score(outputs[i["id"]], i["answer"], match) for i in items}

    def last(kind, key):
        return next((e[key] for e in reversed(events) if e.get("event") == kind), None)

    start = next(e for e in events if e.get("event") == "start")
    record = {} if base else knob_record(knobs)
    return {"format": RUN_FORMAT, "run": name or run_name(knobs, base), "knobs": record,
            "cost": 0 if base else last("trainable", "parameters"), "scores": scores,
            "model": model, "engine": {"name": start.get("engine", "mlx"),
                                        "device": start["device"], **start["versions"]},
            "match": match, "seconds": seconds,
            "train_loss": last("train", "train_loss"), "val_loss": last("val", "val_loss")}


def empty_folder(out):
    out = Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise EngineError("%s: not an empty folder; give a new one" % out)


def prepare(model, eval_path, data=None, base=False, engine_name="auto", match="exact"):
    """Check everything a run needs before any work: the eval items, the model, the engine."""
    items = evalset.load(eval_path)
    evalset.check(items, match, eval_path)
    if not base:
        if data is None:
            raise EngineError("give --data with train.jsonl and valid.jsonl, or --base")
        for part in ("train.jsonl", "valid.jsonl"):
            if not (Path(data) / part).is_file():
                raise EngineError("%s: no %s" % (data, part))
    name = choose(engine_name)
    if os.path.exists(model):
        model = str(Path(model).resolve())
    return items, model, name


def measure_data(model, data):
    """The training data counted with the model's tokenizer (see datacheck)."""
    try:
        tokenizer = datacheck.load_tokenizer(model)
    except (OSError, ValueError, ImportError) as exc:
        raise EngineError("cannot load the tokenizer of %s to check the data: %s" % (model, exc))
    try:
        return datacheck.measure(tokenizer, data)
    except (datacheck.DataError, ValueError) as exc:
        raise EngineError(str(exc))


def data_summary(measured, knobs):
    """What --max-seq-length does to the data; refuses data with nothing left to train on."""
    try:
        return datacheck.summary(measured, knobs["max_seq_length"], knobs["mask_prompt"])
    except datacheck.DataError as exc:
        raise EngineError(str(exc))


def train_and_score(model, items, out, data=None, knobs=None, base=False, name=None,
                    match="exact", max_tokens=64, stop_above=alarm.STOP_ABOVE, engine_name="mlx",
                    measured=None):
    """One run in folder OUT, after prepare(): train (unless base), score, write run.json.
    Training data whose examples would keep no answer token is trained on as a copy without
    them (see datacheck)."""
    knobs = resolve(knobs)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    out = out.resolve()
    checked = None
    if not base:
        measured = measured or measure_data(model, data)
        checked = data_summary(measured, knobs)
        data = datacheck.write(measured, checked, data, out)
    job = {"engine": engine_name, "model": model, "train": not base, "max_tokens": max_tokens,
           "events": str(out / "events.jsonl"), "outputs": str(out / "outputs.jsonl"),
           "eval": [{k: v for k, v in i.items() if k != "answer"} for i in items]}
    if not base:
        job["knobs"] = knobs
        job["adapter_path"] = str(out / "adapter")
        job["tensorboard"] = str(out)
        job["stop_above"] = stop_above
        job["data"] = str(Path(data).resolve())
        if engine_name == "mlx":
            job["mlx"] = mlx_config(knobs, model, Path(data).resolve(), out / "adapter")
    write_json(out / "job.json", job)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    package_root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (package_root, env.get("PYTHONPATH")) if p)
    started = time.monotonic()
    with open(out / "train.log", "w", encoding="utf-8") as log:
        proc = subprocess.run([sys.executable, "-m", ENGINES[engine_name][0],
                               str(out / "job.json")], stdout=log, stderr=subprocess.STDOUT,
                              env=env)
    seconds = round(time.monotonic() - started, 1)
    events = _events(out / "events.jsonl")
    stop = next((e for e in events if e.get("event") == "stopped"), None)
    if proc.returncode == 0 and stop:
        raise Stopped(stop["iteration"], stop["reason"])
    if proc.returncode != 0 or not any(e.get("event") == "done" for e in events):
        raise EngineError("the run failed (exit %d); see %s" % (proc.returncode, out / "train.log"))
    outputs = {}
    with open(out / "outputs.jsonl", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            outputs[row["id"]] = row["output"]
    result = assemble(items, outputs, events, knobs, base, name, match, model, seconds)
    if checked is not None:
        result["data_check"] = datacheck.public(checked)
    write_json(out / "run.json", result)
    return result


def run(model, eval_path, out, data=None, knobs=None, base=False, name=None, match="exact",
        max_tokens=64, stop_above=alarm.STOP_ABOVE, engine_name="auto"):
    """Check, then train (unless base) and score one run in the new or empty folder OUT."""
    empty_folder(out)
    if not base:
        check_steps(resolve(knobs))
    items, model, engine_name = prepare(model, eval_path, data, base, engine_name, match)
    check_knobs(engine_name, resolve(knobs))
    measured = None
    if not base:
        measured = measure_data(model, data)
        data_summary(measured, resolve(knobs))
    return train_and_score(model, items, out, data, knobs, base, name, match, max_tokens,
                           stop_above, engine_name, measured)
