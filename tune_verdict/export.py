# SPDX-License-Identifier: Apache-2.0
"""tune-verdict export: fuse a run's adapter into its base model, score the result on the run's
eval items and compare it with the run item by item."""
import json
import subprocess
import sys
from pathlib import Path

from . import engine, evalset, stats

EXPORT_FORMAT = "tune-verdict-export/1"
ALPHA = 0.05


class ExportError(ValueError):
    """Input export refuses before it fuses anything."""


def _load(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        raise ExportError("%s: cannot be read as JSON" % path)


def pick(path, adapter=True):
    """The run folder to export: PATH itself, or the run a sweep folder's verdict recommends.
    With ADAPTER false, the untuned model's run is a run like any other. Returns (folder, job,
    run)."""
    folder = Path(path)
    if (folder / "sweep.json").is_file():
        sweep = _load(folder / "sweep.json")
        verdict = sweep.get("verdict") if isinstance(sweep.get("verdict"), dict) else {}
        base = sweep.get("base")
        base = base.get("run") if isinstance(base, dict) else base
        chosen = verdict.get("recommended")
        if not chosen:
            raise ExportError("%s: the sweep's verdict recommends no run" % path)
        if chosen == base and adapter:
            raise ExportError("%s: the sweep's verdict recommends the untuned model (%s), so "
                              "there is no adapter to export" % (path, chosen))
        folder = folder / chosen
    if not (folder / "job.json").is_file() or not (folder / "run.json").is_file():
        raise ExportError("%s: not a finished run folder (job.json and run.json) or a sweep "
                          "folder" % folder)
    job, run = _load(folder / "job.json"), _load(folder / "run.json")
    if not isinstance(run.get("scores"), dict) or not run["scores"]:
        raise ExportError("%s: run.json has no scores" % folder)
    if not adapter:
        return folder, job, run
    if not job.get("train"):
        raise ExportError("%s: the untuned model's run has no adapter to export" % folder)
    kind = (job.get("knobs") or {}).get("fine_tune_type", "lora")
    if kind not in ("lora", "dora"):
        raise ExportError("%s: export fuses LoRA and DoRA adapters; this run is %s" % (folder,
                                                                                         kind))
    if not (folder / "adapter").is_dir():
        raise ExportError("%s: no adapter folder" % folder)
    return folder, job, run


def fuse(job, engine_name, adapter, model_dir, dequantize, log):
    """Write the base model with the adapter fused in to MODEL_DIR, in a second process."""
    if engine_name == "mlx":
        argv = ["-m", "mlx_lm.fuse", "--model", job["model"], "--adapter-path", str(adapter),
                "--save-path", str(model_dir)] + (["--dequantize"] if dequantize else [])
    else:
        argv = ["-m", "tune_verdict.torch_worker", "--merge", job["model"], str(adapter),
                str(model_dir)]
    with open(log, "w", encoding="utf-8") as handle:
        code = subprocess.call([sys.executable] + argv, stdout=handle,
                               stderr=subprocess.STDOUT)
    if code != 0 or not (model_dir / "config.json").is_file():
        raise engine.EngineError("fusing failed (exit %d); see %s" % (code, log))


def _outputs(path):
    found = {}
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                found[row["id"]] = row["output"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return found


def compare(run_scores, export_scores, run_outputs, export_outputs, seed=0, other="export"):
    """The export (or OTHER) against the run on the same items: scores, identical answers, items
    changed each way and the paired test's p."""
    ids = sorted(run_scores)
    a = [run_scores[i] for i in ids]
    b = [export_scores[i] for i in ids]
    binary = all(v in (0, 1) for v in a + b)
    if binary:
        p, run_only, export_only = stats.mcnemar(a, b)
    else:
        p = stats.sign_flip(a, b, seed=seed)
        run_only = sum(1 for x, y in zip(a, b) if x > y)
        export_only = sum(1 for x, y in zip(a, b) if y > x)
    same = sum(1 for i in ids if i in run_outputs and run_outputs.get(i) == export_outputs.get(i))
    return {"items": len(ids), "score_run": sum(a) / len(a), "score_" + other: sum(b) / len(b),
            "identical_answers": same, "answers_compared": sum(1 for i in ids if i in run_outputs),
            "better_in_run": run_only, "better_in_" + other: export_only,
            "test": "exact McNemar" if binary else "paired sign-flip permutation",
            "p": p, "alpha": ALPHA, "differs": p < ALPHA}


def items_of(run, eval_path):
    """The eval file's items, which must be the ones RUN was scored on."""
    try:
        items = evalset.load(eval_path)
    except evalset.EvalError as exc:
        raise ExportError(str(exc))
    if {item["id"] for item in items} != set(run["scores"]):
        raise ExportError("%s: its item ids are not the %d the run was scored on"
                          % (eval_path, len(run["scores"])))
    try:
        evalset.check(items, run.get("match", "exact"), eval_path)
    except evalset.EvalError as exc:
        raise ExportError(str(exc))
    return items


def prepare(path, eval_path, out, dequantize=False):
    """Every check before an export writes anything: the run (or a sweep's pick), its engine,
    the eval file and OUT. Returns (folder, job, run, engine name)."""
    folder, job, run = pick(path)
    engine_name = job.get("engine")
    if not isinstance(engine_name, str) or engine_name not in engine.ENGINES:
        raise ExportError("%s: job.json names no engine tune-verdict has" % folder)
    if dequantize and engine_name != "mlx":
        raise ExportError("--dequantize is for MLX runs; PyTorch exports keep the base's dtype")
    items_of(run, eval_path)
    engine.empty_folder(out)
    engine.choose(engine_name)  # installed here, or an EngineError that says what to install
    return folder, job, run, engine_name


def export(path, eval_path, out, dequantize=False):
    """Fuse the run at PATH (or a sweep's pick) into OUT/model, score it in OUT/score, compare it
    with the run and write OUT/export.json. Returns the tune-verdict-export/1 object."""
    folder, job, run, engine_name = prepare(path, eval_path, out, dequantize)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = out / "model"
    fuse(job, engine_name, folder / "adapter", model_dir, dequantize, out / "fuse.log")
    scored = engine.run(str(model_dir), eval_path, out / "score", base=True, name="export",
                        match=run.get("match", "exact"), max_tokens=job.get("max_tokens", 64),
                        engine_name=engine_name)
    result = {"format": EXPORT_FORMAT, "run": run.get("run"), "run_folder": str(folder),
              "base_model": job["model"], "engine": engine_name, "model": str(model_dir),
              "dequantized": bool(dequantize), "eval": str(eval_path)}
    result.update(compare(run["scores"], scored["scores"], _outputs(folder / "outputs.jsonl"),
                          _outputs(out / "score" / "outputs.jsonl")))
    with open(out / "export.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=1)
    return result


def render(result):
    """The export as text."""
    pct = "%.1f%%" if result["test"] == "exact McNemar" else "%.3f"
    scale = 100 if result["test"] == "exact McNemar" else 1
    lines = ["Exported %s (%s) to %s" % (result["run"], result["engine"], result["model"]),
             "Score on %d items: run %s, export %s. Identical answers: %d of %d." % (
                 result["items"], pct % (result["score_run"] * scale),
                 pct % (result["score_export"] * scale), result["identical_answers"],
                 result["answers_compared"]),
             "Better in the run on %d items, in the export on %d; %s p = %.3g." % (
                 result["better_in_run"], result["better_in_export"], result["test"],
                 result["p"])]
    if result["differs"]:
        lines.append("The export differs from the run beyond the noise: it is not the model the "
                     "verdict judged." + (" Try --dequantize." if result["engine"] == "mlx"
                                          and not result["dequantized"] else ""))
    else:
        lines.append("The export answers like the run: no difference beyond the noise.")
    return "\n".join(lines) + "\n"
