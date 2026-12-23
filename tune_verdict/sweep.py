# SPDX-License-Identifier: Apache-2.0
"""A sweep: the base once, then every combination of the knob values, then the verdict."""
import itertools
import json
from pathlib import Path

from . import alarm, datacheck, engine
from .verdict import decide, parse_run

SWEEP_FORMAT = "tune-verdict-sweep/1"
MAX_RUNS = 64
SHORT = {"fine_tune_type": "", "rank": "r", "lora_alpha": "a", "dropout": "d",
         "learning_rate": "lr", "iters": "i", "batch_size": "b", "layers": "l",
         "max_seq_length": "s", "optimizer": "", "lr_schedule": "", "warmup": "w",
         "grad_accumulation": "ga", "seed": "seed"}


class SweepError(ValueError):
    """A sweep that cannot start, with the reason."""


def grid(values):
    """Every combination of VALUES ({knob: [value, ...]}) and the run name of each."""
    varied = [k for k in SHORT if len(values.get(k, ())) > 1]
    keys = list(values)
    combos = [dict(zip(keys, c)) for c in itertools.product(*(values[k] for k in keys))]
    if len(combos) > MAX_RUNS:
        raise SweepError("%d combinations; a sweep runs at most %d" % (len(combos), MAX_RUNS))
    named = []
    for knobs in combos:
        if varied:
            name = "-".join("%s%s" % (SHORT[k], "%g" % knobs[k] if isinstance(knobs[k], float)
                                      else knobs[k]) for k in varied)
        else:
            name = engine.run_name(engine.resolve(knobs))
        named.append((name, knobs))
    if len({n for n, _ in named}) < len(named):
        raise SweepError("two combinations get the same run name; give values that differ more")
    return named


def plan(model, eval_path, data, out, values, engine_name="auto", match="exact"):
    """Every check a sweep makes before any work: the named combinations, the eval items, the
    model and the engine. Raises SweepError, EngineError or EvalError."""
    named = grid(values)
    for _, knobs in named:
        engine.check_steps(engine.resolve(knobs))
    engine.empty_folder(out)
    items, model, engine_name = engine.prepare(model, eval_path, data, engine_name=engine_name,
                                               match=match)
    for _, knobs in named:
        engine.check_knobs(engine_name, engine.resolve(knobs))
    measured = engine.measure_data(model, data)
    for _, knobs in named:
        engine.data_summary(measured, engine.resolve(knobs))
    return named, items, model, engine_name


def run(model, eval_path, data, out, values, match="exact", max_tokens=64,
        stop_above=alarm.STOP_ABOVE, alpha=0.05, report=lambda line: None, engine_name="auto"):
    """Score the base, train and score each combination, then judge the finished runs."""
    named, items, model, engine_name = plan(model, eval_path, data, out, values, engine_name,
                                            match)
    out = Path(out)
    common = {"match": match, "max_tokens": max_tokens, "engine_name": engine_name}
    measured = engine.measure_data(model, data)
    base = engine.train_and_score(model, items, out / "base", base=True, **common)
    report("base: %d of %d right, scored in %g s" % (sum(base["scores"].values()),
                                                      len(items), base["seconds"]))
    rows, finished, stopped = [], [], []
    for number, (name, knobs) in enumerate(named, 1):
        row = {"run": name, "folder": name}
        try:
            result = engine.train_and_score(model, items, out / name, data, knobs,
                                            name=name, stop_above=stop_above,
                                            measured=measured, **common)
        except engine.Stopped as stop:
            row.update(status="stopped", iteration=stop.iteration, reason=stop.reason)
            stopped.append({"run": name, "knobs": engine.knob_record(engine.resolve(knobs))})
            line = "stopped at iteration %s: %s" % (stop.iteration, stop.reason)
        except engine.EngineError as exc:
            row.update(status="failed", reason=str(exc))
            line = "failed: %s" % exc
        else:
            finished.append(result)
            right = sum(result["scores"].values())
            row.update(status="done", score=right / len(items), val_loss=result["val_loss"],
                       seconds=result["seconds"])
            line = "%d of %d right, validation loss %s, %g s" % (
                right, len(items), "-" if result["val_loss"] is None
                else "%.3f" % result["val_loss"], result["seconds"])
        rows.append(row)
        report("[%d/%d] %s: %s" % (number, len(named), name, line))
        cut = row["status"] == "done" and datacheck.describe(result["data_check"])
        if cut:
            report("  " + cut)
    verdict = None
    if finished:
        verdict = decide([parse_run(r, r["run"]) for r in finished],
                         base=parse_run(base, "base"), alpha=alpha, stopped=stopped)
    summary = {"format": SWEEP_FORMAT, "base": "base", "runs": rows, "verdict": verdict}
    with open(out / "sweep.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
        handle.write("\n")
    return summary
