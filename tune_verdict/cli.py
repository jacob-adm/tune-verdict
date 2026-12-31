# SPDX-License-Identifier: Apache-2.0
"""tune-verdict: say which tuning runs are better than which, beyond the noise."""
import argparse
import glob
import json
import os
import sys

from . import __version__
from . import alarm, board, datacheck, engine, evalset, modelcheck, sweep
from .evalset import MATCHES, EvalError
from .verdict import InputError, decide, parse_run

USAGE = """\
tune-verdict verdict [--json] [--base FILE] [--alpha A] RUN_FILE...
       tune-verdict run --model M --eval FILE --out DIR (--data DIR | --base) [KNOB...] [--json]
       tune-verdict sweep --model M --data DIR --eval FILE --out DIR [--KNOB V1,V2...] [--json]
       tune-verdict serve [--port N] DIR
       tune-verdict mcp
       tune-verdict check [--json] [--hub [--revision R]] [--batch-size N ...] MODEL
       tune-verdict export RUN_OR_SWEEP --eval FILE --out DIR [--dequantize] [--json]
       tune-verdict compare RUN_OR_SWEEP --eval FILE (--ollama|--openai) MODEL [--host H] [--json]
       tune-verdict plan (--eval FILE | --items N) [--changed P1,P2...] [--runs K] [--gain G] [--json]
       tune-verdict template GGUF --against TEMPLATE --eval FILE [--json]
       tune-verdict changes [--metric NAME] [--lower-is-better] [--alpha A] [--json] ORIGINAL CHANGE...
       tune-verdict --version"""

MAX_BYTES = 64 * 1024 * 1024


def _alpha(text):
    try:
        value = float(text)
    except ValueError:
        value = None
    if value is None or not 0.0001 <= value <= 0.2:
        raise argparse.ArgumentTypeError("--alpha must be 0.0001 to 0.2")
    return value


def _number(kind, low, high, flag):
    def check(text):
        try:
            value = kind(text)
        except ValueError:
            value = None
        if value is None or not low <= value <= high:
            raise argparse.ArgumentTypeError("%s must be %s to %s" % (flag, low, high))
        return value
    return check


def _stop_above(text):
    try:
        value = float(text)
    except ValueError:
        value = None
    if value is None or not (value == 0 or 1 <= value <= 1000):
        raise argparse.ArgumentTypeError("--stop-above must be 0 (off) or 1 to 1000")
    return value


def _many(check, flag):
    def values(text):
        out = [check(part.strip()) for part in text.split(",")]
        for value in out:
            if out.count(value) > 1:
                raise argparse.ArgumentTypeError("%s: %s is given twice" % (flag, value))
        return out
    return values


def _choice(options, flag):
    def check(text):
        if text not in options:
            raise argparse.ArgumentTypeError("%s must be one of %s" % (flag, ", ".join(options)))
        return text
    check.options = options
    return check


# (flag, check, help) for each knob; the defaults are engine.KNOBS.
KNOB_FLAGS = [
    ("--fine-tune-type", _choice(("lora", "dora", "full"), "--fine-tune-type"),
     "lora, dora or full"),
    ("--rank", _number(int, 1, 1024, "--rank"), "LoRA rank"),
    ("--lora-alpha", _number(float, 0.001, 100000, "--lora-alpha"),
     "LoRA alpha (default 2 x rank); on MLX, scale = alpha / rank"),
    ("--dropout", _number(float, 0.0, 0.9, "--dropout"), "LoRA dropout"),
    ("--learning-rate", _number(float, 1e-9, 1.0, "--learning-rate"), None),
    ("--iters", _number(int, 1, 10000000, "--iters"), "training steps"),
    ("--batch-size", _number(int, 1, 4096, "--batch-size"), None),
    ("--layers", _number(int, -1, 100000, "--layers"), "layers to train, from the last; -1 for all"),
    ("--max-seq-length", _number(int, 16, 1048576, "--max-seq-length"), None),
    ("--optimizer", _choice(("adam", "adamw", "sgd", "adafactor", "muon"), "--optimizer"),
     "adam, adamw, sgd, adafactor or muon"),
    ("--lr-schedule", _choice(engine.SCHEDULES, "--lr-schedule"),
     "constant, cosine or linear; cosine and linear fall towards 0 by the last step"),
    ("--warmup", _number(int, 0, 10000000, "--warmup"),
     "steps over which the learning rate rises from 0, less than --iters"),
    ("--grad-accumulation", _number(int, 1, 1024, "--grad-accumulation"),
     "batches per optimizer step; --iters counts optimizer steps"),
    ("--seed", _number(int, 0, 2 ** 32 - 1, "--seed"), None),
]


def _knob_args(p, many):
    """The knob flags; with MANY each takes a comma list of values to sweep."""
    p.add_argument("--engine", choices=("auto",) + tuple(engine.ENGINES), default="auto",
                   help="mlx (Apple Silicon) or torch (PyTorch, PEFT and TRL); auto picks mlx "
                        "when mlx-lm is installed, else torch (default auto)")
    for flag, check, text in KNOB_FLAGS:
        dest = flag[2:].replace("-", "_")
        default = engine.KNOBS[dest]
        shown = "" if default is None else " (default %s)" % default
        p.add_argument(flag, dest=dest, type=_many(check, flag) if many else check,
                       default=None if many else default, metavar="V1,V2" if many else None,
                       help=(text or "") + shown)
    p.add_argument("--mask-prompt", action="store_true", help="train on the answers only")
    p.add_argument("--grad-checkpoint", action="store_true", help="less memory, slower")
    p.add_argument("--steps-per-eval", type=_number(int, 1, 10000000, "--steps-per-eval"),
                   default=engine.KNOBS["steps_per_eval"])
    p.add_argument("--steps-per-report", type=_number(int, 1, 10000000, "--steps-per-report"),
                   default=engine.KNOBS["steps_per_report"])
    p.add_argument("--stop-above", type=_stop_above, default=alarm.STOP_ABOVE,
                   help="stop a run whose loss rises above this many times its starting "
                        "validation loss, or is not finite; 0 turns the alarm off (default 2)")
    p.add_argument("--match", choices=MATCHES, default="exact",
                   help="exact: first line equals the answer; contains: answer anywhere; "
                        "json: the output's JSON value equals the answer's")
    p.add_argument("--max-tokens", type=_number(int, 1, 8192, "--max-tokens"), default=64)


def parser():
    p = argparse.ArgumentParser(
        prog="tune-verdict", usage=USAGE,
        description="Say which tuning runs score better than which on your own eval set, "
                    "beyond the noise. Exits 0 when one run is supported (it beats every other "
                    "run and, with --base, the base), 1 when it is not, 2 on an error.")
    p.add_argument("--version", action="version", version="tune-verdict %s" % __version__)
    sub = p.add_subparsers(dest="command", metavar="COMMAND")
    v = sub.add_parser(
        "verdict", usage=USAGE.splitlines()[0],
        help="compare runs item by item and name a winner only beyond the noise",
        description="Compare runs item by item. Pass/fail scores use an exact McNemar test, "
                    "other scores a paired permutation test; Holm's correction covers the "
                    "comparisons together.")
    v.add_argument("files", metavar="RUN_FILE", nargs="+",
                   help="one tune-verdict-run/1 JSON object per run")
    v.add_argument("--base", metavar="FILE", help="the untuned model's run file")
    v.add_argument("--alpha", type=_alpha, default=0.05,
                   help="significance level for the comparisons together (default 0.05)")
    v.add_argument("--json", action="store_true", help="print one tune-verdict-verdict/1 object")

    k = engine.KNOBS
    r = sub.add_parser(
        "run", usage=USAGE.splitlines()[1].strip(),
        help="train one run with MLX or PyTorch and score the eval set",
        description="Train one run with mlx-lm or PyTorch (LoRA, DoRA or full fine-tuning) "
                    "from knob settings, then score the eval set item by item and write run.json for "
                    "tune-verdict verdict. With --base, score the untuned model and train nothing.")
    r.add_argument("--model", required=True,
                   help="local model folder (MLX or Transformers) or Hugging Face repo id")
    r.add_argument("--eval", required=True, metavar="FILE",
                   help='eval set: one {"id", "messages" or "prompt", "answer"} per line')
    r.add_argument("--out", required=True, metavar="DIR", help="new or empty folder for the run")
    r.add_argument("--data", metavar="DIR",
                   help="folder with train.jsonl and valid.jsonl in an mlx-lm data format")
    r.add_argument("--base", action="store_true", help="score the untuned model; train nothing")
    r.add_argument("--name", help="run name (default: from the knobs, or base)")
    _knob_args(r, many=False)
    r.add_argument("--json", action="store_true", help="print the run file instead of a summary")

    w = sub.add_parser(
        "sweep", usage=USAGE.splitlines()[2].strip(),
        help="train every combination of knob values, then give the verdict",
        description="Score the untuned model once, then train and score one run for every "
                    "combination of the knob values given (comma lists, at most 64 "
                    "combinations), each in its own folder under --out, with its losses "
                    "logged for TensorBoard. Runs the blow-up alarm stops are left out. Ends "
                    "with the verdict over the finished runs against the base, and its exit "
                    "code.")
    w.add_argument("--model", required=True,
                   help="local model folder (MLX or Transformers) or Hugging Face repo id")
    w.add_argument("--data", required=True, metavar="DIR",
                   help="folder with train.jsonl and valid.jsonl in an mlx-lm data format")
    w.add_argument("--eval", required=True, metavar="FILE",
                   help='eval set: one {"id", "messages" or "prompt", "answer"} per line')
    w.add_argument("--out", required=True, metavar="DIR", help="new or empty folder for the sweep")
    _knob_args(w, many=True)
    w.add_argument("--alpha", type=_alpha, default=0.05,
                   help="significance level for the verdict (default 0.05)")
    w.add_argument("--json", action="store_true",
                   help="print one tune-verdict-sweep/1 object; progress goes to standard error")

    b = sub.add_parser(
        "serve", usage=USAGE.splitlines()[3].strip(),
        help="show a sweep's losses and verdict on a local page, live while it trains",
        description="Serve a read-only page for a sweep folder, or any folder of run folders, "
                    "on 127.0.0.1: the verdict, each run's score against the base, the runs and "
                    "their loss curves. The page updates while runs train. Ctrl-C stops it.")
    b.add_argument("folder", metavar="DIR", help="a sweep folder or a folder of run folders")
    b.add_argument("--port", type=_number(int, 0, 65535, "--port"), default=8765,
                   help="port on 127.0.0.1 (default 8765; 0 picks a free one)")

    sub.add_parser(
        "mcp", usage=USAGE.splitlines()[4].strip(),
        help="serve the verdict and sweeps to a coding agent over MCP (stdio)",
        description="An MCP server over standard input and output, for a coding agent: judge "
                    "run files, list the engines, and start, follow and stop sweeps. Serves the "
                    "2026-07-28 protocol and clients that open with initialize.")
    c = sub.add_parser(
        "check", usage=USAGE.splitlines()[5].strip(),
        help="say what a model folder holds and what would stop a run, before tuning it",
        description="Read a local model folder without loading the weights: architecture, "
                    "parameters and bytes from the safetensors headers, tokenizer and chat "
                    "template, license, pickle files and model code. Exits 0 with no problem, "
                    "1 with one, 2 on an error.")
    c.add_argument("folder", metavar="MODEL", help="a local model folder, or with --hub a "
                   "Hugging Face repo id (ORG/NAME)")
    c.add_argument("--hub", action="store_true",
                   help="check the Hugging Face repo MODEL without downloading its weights; the "
                        "only use of the network (HF_TOKEN for gated or private repos)")
    c.add_argument("--revision", default="main", help="with --hub: branch, tag or commit "
                   "(default main)")
    c.add_argument("--json", action="store_true", help="print the tune-verdict-check/1 object")
    for flag, check, text in KNOB_FLAGS:
        dest = flag[2:].replace("-", "_")
        if dest in modelcheck.MEMORY_KNOBS:
            c.add_argument(flag, dest=dest, type=check, default=engine.KNOBS[dest],
                           help="%s for the memory estimate (default %s)"
                                % (text or flag[2:].replace("-", " "), engine.KNOBS[dest]))
    c.add_argument("--grad-checkpoint", action="store_true",
                   help="estimate memory with grad checkpointing")
    x = sub.add_parser(
        "export", usage=USAGE.splitlines()[6].strip(),
        help="fuse a run's adapter into its model and show the result answers like the run",
        description="Fuse a run's LoRA adapter into its base model (a sweep folder: the run its "
                    "verdict recommends), score the result on the same eval items and compare "
                    "it with the run item by item. Exits 0 when the export does not differ "
                    "beyond the noise, 1 when it does, 2 on an error.")
    x.add_argument("folder", metavar="RUN_OR_SWEEP", help="a run folder or a sweep folder")
    x.add_argument("--eval", required=True, help="the eval file the run was scored on")
    x.add_argument("--out", required=True, help="new or empty folder: model/, score/ and "
                   "export.json")
    x.add_argument("--dequantize", action="store_true",
                   help="MLX: write the fused model unquantized (larger, no re-quantizing)")
    x.add_argument("--json", action="store_true", help="print the tune-verdict-export/1 object")
    o = sub.add_parser(
        "compare", usage=USAGE.splitlines()[7].strip(),
        help="score the run's eval items through a model Ollama or an OpenAI-compatible server "
             "serves and compare it with the run",
        description="Score a run's eval items (a sweep folder: the run its verdict recommends) "
                    "through a model Ollama or an OpenAI-compatible server (LM Studio, "
                    "llama-server) serves, greedy, with the run's match rule and max tokens, and "
                    "compare the answers with the run's item by item. Exits 0 when the served "
                    "copy does not differ beyond the noise, 1 when it does, 2 on an error.")
    o.add_argument("folder", metavar="RUN_OR_SWEEP", help="a run folder or a sweep folder")
    o.add_argument("--eval", required=True, help="the eval file the run was scored on")
    target = o.add_mutually_exclusive_group(required=True)
    target.add_argument("--ollama", metavar="MODEL",
                        help="an Ollama model (as `ollama list` names it)")
    target.add_argument("--openai", metavar="MODEL",
                        help="a model an OpenAI-compatible server lists at /v1/models")
    o.add_argument("--host", help="the server's host:port or URL; the eval items are sent there "
                   "(default: Ollama OLLAMA_HOST, else 127.0.0.1:11434; OpenAI-compatible "
                   "127.0.0.1:1234, LM Studio's)")
    o.add_argument("--json", action="store_true",
                   help="print the tune-verdict-compare/1 object")
    n = sub.add_parser(
        "plan", usage=USAGE.splitlines()[8].strip(),
        help="before training: the smallest gain the eval set can show, and the items a gain "
             "needs",
        description="Before any training, from the number of eval items: the smallest gain "
                    "(points) the verdict's exact paired test finds with the power asked, for "
                    "each share of items that change between two runs; with --gain, the items "
                    "that gain needs. Reads no model and trains nothing.")
    size = n.add_mutually_exclusive_group(required=True)
    size.add_argument("--eval", help="the eval file; its items are counted, after its checks")
    size.add_argument("--items", type=_number(int, 1, evalset.MAX_ITEMS, "--items"),
                      help="an item count, for an eval set not written yet")
    n.add_argument("--changed", type=_many(_number(float, 0.1, 100, "--changed"), "--changed"),
                   default=[5.0, 10.0, 20.0], metavar="P1,P2",
                   help="percent of items one run gets right and the other wrong (default "
                        "5,10,20)")
    n.add_argument("--runs", type=_number(int, 1, 10000, "--runs"), default=1,
                   help="comparisons the verdict makes, such as a sweep's runs against the base; "
                        "alpha is split as Holm's strictest step (default 1)")
    n.add_argument("--alpha", type=_alpha, default=0.05, help="significance level (default 0.05)")
    n.add_argument("--power", type=_number(float, 0.5, 0.99, "--power"), default=0.8,
                   help="chance of finding the gain, 0.5 to 0.99 (default 0.8)")
    n.add_argument("--gain", type=_number(float, 0.1, 100, "--gain"),
                   help="a gain in points (3 for 3 points): also print the items it needs")
    n.add_argument("--json", action="store_true", help="print the tune-verdict-plan/1 object")
    t = sub.add_parser(
        "template", usage=USAGE.splitlines()[9].strip(),
        help="say whether a GGUF's chat template changes the prompts and the scores",
        description="Serve a GGUF with llama.cpp's llama-server, once with the chat template in "
                    "the file and once with another, such as its original model's, and compare "
                    "the prompts built for your eval items. Only when they differ, score the "
                    "items with both, greedy, and compare item by item. Exits 0 when the scores "
                    "do not differ beyond the noise, 1 when they do, 2 on an error.")
    t.add_argument("gguf", metavar="GGUF", help="a local GGUF file")
    t.add_argument("--against", required=True, metavar="TEMPLATE",
                   help="a chat template file, or a model folder that has one")
    t.add_argument("--eval", required=True, metavar="FILE",
                   help='eval set: one {"id", "messages", "answer"} per line; with "tools", '
                        '"call" can take the place of "answer"')
    t.add_argument("--match", choices=MATCHES, default="exact", help="as for run")
    t.add_argument("--max-tokens", type=_number(int, 1, 65536, "--max-tokens"), default=2048,
                   help="tokens for one answer, any reasoning included (default 2048)")
    t.add_argument("--ctx-size", type=_number(int, 256, 1048576, "--ctx-size"), default=8192,
                   help="llama-server's context, prompt and answer together (default 8192)")
    t.add_argument("--llama-server", metavar="PATH",
                   help="the llama-server program (default: the one on PATH)")
    t.add_argument("--json", action="store_true",
                   help="print the tune-verdict-template/1 object")
    h = sub.add_parser(
        "changes", usage=USAGE.splitlines()[10].strip(),
        help="say which changes to a prompt, model or app beat the original, from repeated runs",
        description="Compare every change with the original over repeated runs of each. Give one "
                    "folder per version, holding one results file per repeat: a test run saved "
                    "by DeepEval, or a tune-verdict-run/1 file. Each change is better, worse or "
                    "can't tell, corrected for the number of changes. Exits 0 when at least one "
                    "change is better, 1 when none is, 2 on an error.")
    h.add_argument("original", metavar="ORIGINAL", help="the original's folder")
    h.add_argument("changes", metavar="CHANGE", nargs="+", help="a change's folder")
    h.add_argument("--metric", metavar="NAME",
                   help="the DeepEval metric to judge; needed when the files hold several")
    h.add_argument("--lower-is-better", action="store_true",
                   help="lower scores are better, such as a cost or an error rate")
    h.add_argument("--alpha", type=_alpha, default=0.05,
                   help="significance level for the comparisons together (default 0.05)")
    h.add_argument("--json", action="store_true",
                   help="print the tune-verdict-changes/1 object")
    return p


def read_json(path):
    """The JSON in a results file; raises InputError naming the file."""
    try:
        with open(path, "rb") as handle:
            data = handle.read(MAX_BYTES + 1)
    except OSError:
        raise InputError("%s: cannot be read" % path)
    if len(data) > MAX_BYTES:
        raise InputError("%s: larger than %d MiB" % (path, MAX_BYTES // (1024 * 1024)))
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise InputError("%s: not JSON" % path)


def load_run(path):
    """One run file, checked; raises InputError naming the file."""
    return parse_run(read_json(path), path)


def _p(value):
    return "p<0.0001" if value < 0.0001 else "p=%.4f" % value


def _cost(value):
    if value is None:
        return "-"
    return "{:,}".format(int(value)) if float(value).is_integer() else "%g" % value


def render(result):
    """The verdict as text."""
    runs = result["runs"]
    lines = ["%d items, scored %s; alpha %g for the comparisons together."
             % (result["items"], result["scores"], result["alpha"])]
    if result["base"]:
        b = result["base"]
        lines.append("Base (%s): score %.3f (95%% interval %.3f-%.3f)."
                     % (b["run"], b["score"], b["interval"][0], b["interval"][1]))
    head = ["run", "score", "95% interval", "vs best", "cost"] + (["vs base"] if result["base"] else [])
    rows = []
    for t in sorted(runs, key=lambda t: t["run"]):
        vs_best = "best" if t["status"] == "best" else "%s (%s)" % (t["status"], _p(t["vs_best"]["p"]))
        cells = [t["run"], "%.3f" % t["score"], "%.3f-%.3f" % tuple(t["interval"]), vs_best,
                 _cost(t["cost"])]
        if result["base"]:
            cells.append("%s (%s)" % (t["vs_base"]["result"], _p(t["vs_base"]["p"])))
        rows.append(cells)
    widths = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    for r in [head] + rows:
        lines.append("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
    lines.append("")
    lines.append(result["reason"])
    lines.append("Recommended: %s." % result["recommended"])
    lines.extend(result["notes"])
    if result.get("settings"):
        lines.extend(_render_settings(result["settings"], bool(result["base"])))
    return "\n".join(lines) + "\n"


def _versus(t, key):
    if t.get("status") == "best" and key == "vs_best":
        return "best"
    c = t[key]
    label = t["status"] if key == "vs_best" else c["result"]
    return "%s (%s, %s)" % (label, _p(c["p"]), "seeds" if c["p_seeds"] >= c["p_items"] else "items")


def _render_settings(s, with_base):
    """The settings section: runs that share every knob but the seed."""
    lines = ["", "Settings: runs that share every knob but the seed%s."
             % (" (these differ: %s)" % ", ".join(s["knobs"]) if s["knobs"] else "")]
    head = ["setting", "seeds", "mean", "spread", "vs best", "cost"] + (["vs base"] if with_base else [])
    rows = []
    for t in s["rows"]:
        lost = len(t.get("stopped", []))
        cells = [t["setting"], "%d%s" % (len(t["runs"]) + lost, " (%d stopped)" % lost if lost else ""),
                 "%.3f" % t["score"],
                 "%.3f-%.3f" % tuple(t["spread"]), _versus(t, "vs_best"), _cost(t["cost"])]
        if with_base:
            cells.append(_versus(t, "vs_base"))
        rows.append(cells)
    widths = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    for r in [head] + rows:
        lines.append("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
    lines += ["", s["reason"]] + s["notes"]
    return lines


def main(argv=None, stdout=None, stderr=None):
    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    args = parser().parse_args(argv)
    if args.command == "run":
        return _run(args, stdout, stderr)
    if args.command == "sweep":
        return _sweep(args, stdout, stderr)
    if args.command == "serve":
        return _serve(args, stdout, stderr)
    if args.command == "check":
        try:
            if args.revision != "main" and not args.hub:
                raise modelcheck.CheckError("--revision is for --hub")
            from . import hub
            source = hub.Hub(args.folder, args.revision) if args.hub else None
            result = modelcheck.check(args.folder, {k: getattr(args, k)
                                                    for k in modelcheck.MEMORY_KNOBS}, source)
        except modelcheck.CheckError as exc:
            stderr.write("tune-verdict: %s\n" % exc)
            return 2
        stdout.write(json.dumps(result, indent=1) + "\n" if args.json
                     else modelcheck.render(result))
        return 0 if result["ok"] else 1
    if args.command == "compare":
        from . import served
        try:
            server = served.Ollama(args.host) if args.ollama else served.OpenAI(args.host)
            result = served.compare(args.folder, args.eval, server, args.ollama or args.openai)
        except served.export.ExportError as exc:
            stderr.write("tune-verdict: %s\n" % exc)
            return 2
        stdout.write(json.dumps(result, indent=1) + "\n" if args.json else served.render(result))
        return 1 if result["differs"] else 0
    if args.command == "export":
        from . import export
        try:
            result = export.export(args.folder, args.eval, args.out, args.dequantize)
        except (export.ExportError, engine.EngineError, EvalError) as exc:
            stderr.write("tune-verdict: %s\n" % exc)
            return 2
        except engine.Stopped as stop:
            stderr.write("tune-verdict: scoring the export stopped: %s\n" % stop)
            return 2
        stdout.write(json.dumps(result, indent=1) + "\n" if args.json else export.render(result))
        return 1 if result["differs"] else 0
    if args.command == "plan":
        from . import plan
        try:
            result = plan_of(args)
        except (plan.PlanError, EvalError) as exc:
            stderr.write("tune-verdict: %s\n" % exc)
            return 2
        stdout.write(json.dumps(result, indent=1) + "\n" if args.json else plan.render(result))
        return 0
    if args.command == "template":
        from . import template
        try:
            result = template.compare(
                args.gguf, args.against, args.eval, args.match, args.max_tokens, args.ctx_size,
                args.llama_server, lambda line: (stderr.write(line + "\n"), stderr.flush()))
        except template.export.ExportError as exc:
            stderr.write("tune-verdict: %s\n" % exc)
            return 2
        stdout.write(json.dumps(result, indent=1) + "\n" if args.json
                     else template.render(result))
        return 1 if result["differs"] else 0
    if args.command == "changes":
        from . import changes
        try:
            result = changes.judge([changes.load(f, read_json, args.metric,
                                                 args.lower_is_better)
                                    for f in [args.original] + args.changes], args.alpha,
                                   args.lower_is_better)
        except InputError as exc:
            stderr.write("tune-verdict: %s\n" % exc)
            return 2
        stdout.write(json.dumps(result, indent=1) + "\n" if args.json
                     else changes.render(result))
        return 0 if result["better"] else 1
    if args.command == "mcp":
        from . import mcp
        mcp.serve(mcp.Server(), sys.stdin, stdout)
        return 0
    if args.command != "verdict":
        parser().print_usage(stderr)
        return 2
    try:
        runs = [load_run(f) for f in _expanded(args.files)]
        base = load_run(args.base) if args.base else None
        result = decide(runs, base=base, alpha=args.alpha)
    except InputError as exc:
        stderr.write("tune-verdict: %s\n" % exc)
        return 2
    stdout.write(json.dumps(result, indent=1) + "\n" if args.json else render(result))
    return 0 if result["supported"] else 1


def _run(args, stdout, stderr):
    if args.base and args.data:
        stderr.write("tune-verdict: give --data or --base, not both\n")
        return 2
    knobs = {name: getattr(args, name) for name in engine.KNOBS}
    try:
        result = engine.run(args.model, args.eval, args.out, data=args.data, knobs=knobs,
                            base=args.base, name=args.name, match=args.match,
                            max_tokens=args.max_tokens, stop_above=args.stop_above,
                            engine_name=args.engine)
    except (engine.EngineError, EvalError) as exc:
        stderr.write("tune-verdict: %s\n" % exc)
        return 2
    except engine.Stopped as stop:
        stdout.write("%s: %s. Nothing was scored. Logs: %s\n" % (
            args.name or engine.run_name(engine.resolve(knobs)), stop, args.out))
        return 1
    if args.json:
        stdout.write(json.dumps(result, indent=1) + "\n")
        return 0
    right, n = sum(result["scores"].values()), len(result["scores"])
    if args.base:
        done = "scored without training in %g s" % result["seconds"]
    else:
        done = "trained %d iterations in %g s, validation loss %s, %s trainable parameters" % (
            args.iters, result["seconds"],
            "-" if result["val_loss"] is None else "%.3f" % result["val_loss"],
            _cost(result["cost"]))
    cut = result.get("data_check") and datacheck.describe(result["data_check"])
    if cut:
        stdout.write(cut + "\n")
    stdout.write("%s: %s.\n%d of %d right (%s match). Run file: %s\n" % (
        result["run"], done, right, n, result["match"], os.path.join(args.out, "run.json")))
    return 0


def plan_of(args):
    """The plan for parsed plan arguments."""
    from . import plan
    items = len(evalset.load(args.eval, tools=True)) if args.eval else args.items
    return plan.plan(items, args.changed, args.runs, args.alpha, args.power, args.gain,
                     eval_path=args.eval)


def sweep_values(args):
    """The knob values of parsed sweep arguments, each a list."""
    values = {}
    for name in engine.KNOBS:
        given = getattr(args, name)
        if isinstance(given, list):
            values[name] = given
        elif given is not None:
            values[name] = [given]
    return values


def _sweep(args, stdout, stderr):
    values = sweep_values(args)
    progress = stderr if args.json else stdout
    try:
        result = sweep.run(args.model, args.eval, args.data, args.out, values,
                           match=args.match, max_tokens=args.max_tokens,
                           stop_above=args.stop_above, alpha=args.alpha, engine_name=args.engine,
                           report=lambda line: (progress.write(line + "\n"), progress.flush()))
    except (sweep.SweepError, engine.EngineError, EvalError) as exc:
        stderr.write("tune-verdict: %s\n" % exc)
        return 2
    verdict = result["verdict"]
    if args.json:
        stdout.write(json.dumps(result, indent=1) + "\n")
    elif verdict is None:
        stdout.write("\nNo run finished, so there is no verdict.\n")
    else:
        stdout.write("\n" + render(verdict))
    if not args.json:
        stdout.write("Losses for TensorBoard: tensorboard --logdir %s\n" % args.out)
    return 0 if verdict and verdict["supported"] else 1


def _serve(args, stdout, stderr):
    try:
        server = board.make_server(args.folder, args.port)
    except board.BoardError as exc:
        stderr.write("tune-verdict: %s\n" % exc)
        return 2
    stdout.write("Board for %s: http://127.0.0.1:%d/ (Ctrl-C to stop)\n"
                 % (args.folder, server.server_address[1]))
    stdout.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _expanded(files):
    """FILES with * and ? filled in on Windows, whose shells leave that to the command."""
    if os.name != "nt":
        return files
    found = []
    for name in files:
        pattern = glob.escape(name).replace("[*]", "*").replace("[?]", "?")
        found += sorted(glob.glob(pattern)) or [name]
    return found


def run():
    # Windows reads and writes pipes in an older encoding; MCP messages are UTF-8. A character the
    # terminal cannot show is written as its number, so it never ends a command.
    if sys.stdin is not None:
        sys.stdin.reconfigure(encoding="utf-8", errors="surrogateescape")
    if sys.stdout is not None:
        sys.stdout.reconfigure(errors="backslashreplace")
    sys.exit(main())
