# SPDX-License-Identifier: Apache-2.0
"""MCP server: judge run files, start, follow and stop sweeps, and export a sweep's pick, from a
coding agent.

Over stdio (JSON-RPC 2.0, one message per line). It serves both protocol eras: the stateless
2026-07-28 revision, where every request names its protocol version in _meta, and clients that
still open with initialize (2025-11-25, 2025-06-18), which get that revision's wire format for
the rest of the process. A sweep (or an export) runs as its own `tune-verdict sweep` (or
`export`) process in its own session (on Windows, its own job), so it outlives the server; the
server can stop only the ones it started.
"""
import contextlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

from . import __version__, board, cli, engine, export, modelcheck, sweep
from .evalset import MATCHES, EvalError
from .verdict import InputError, decide

if os.name == "nt":
    from . import windows

MODERN = ("2026-07-28",)
LEGACY = ("2025-11-25", "2025-06-18")
META = "io.modelcontextprotocol/"
TTL_MS = 3600000  # the tool list never changes while the server runs
STOP_WAIT = 10  # seconds a stopped sweep and its training process get to end, then to die
LOG_LINES = 20

INSTRUCTIONS = (
    "verdict judges run files item by item and names a winner only beyond the noise; read its "
    "reason and recommended fields; when runs differ only by seed, its settings field judges "
    "each setting of the knobs over its seeds. start_sweep checks everything first and returns "
    "at once; a sweep takes minutes to hours, so call sweep_status now and then, not in a tight "
    "loop. check_model reads a model folder before a sweep and names what would stop one; "
    "plan says how small a gain the eval set can show, so call it before a sweep. "
    "The run verdict leaves out a run the blow-up alarm stopped; a sweep's settings count it "
    "in its setting as a run that got every item wrong when scores are pass/fail. To hand over "
    "the pick as a model, start_export fuses it and scores the result against the run; follow "
    "it with export_status, and do not give the person an export whose result has differs true "
    "as the recommended run.")


class ToolError(Exception):
    """A call answered with isError: bad arguments, or input the commands refuse."""


class ProtocolError(Exception):
    """A request answered with a JSON-RPC error."""

    def __init__(self, code, message, data=None):
        Exception.__init__(self, message)
        self.code, self.data = code, data


# --- arguments --------------------------------------------------------------------------------

def _text(args, key, required=True):
    value = args.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value:
        raise ToolError("argument %s: a non-empty string is required" % key)
    if any(ch in value for ch in "\n\r\0"):
        raise ToolError("argument %s: must not contain a line break or NUL" % key)
    return value


def _number(args, key):
    value = args.get(key)
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
        raise ToolError("argument %s: a number is required" % key)
    return value


def _flag(args, key):
    value = args.get(key, False)
    if not isinstance(value, bool):
        raise ToolError("argument %s: true or false" % key)
    return value


def _check(args, allowed):
    if not isinstance(args, dict):
        raise ToolError("arguments must be an object")
    extra = sorted(set(args) - set(allowed))
    if extra:
        raise ToolError("unknown argument: %s" % ", ".join(extra))


# --- tools ------------------------------------------------------------------------------------

def _parse(argv):
    """The CLI's parse of ARGV, its own checks included; a refusal becomes a ToolError."""
    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            return cli.parser().parse_args(argv)
    except SystemExit:
        message = errors.getvalue().strip().splitlines()[-1]
        raise ToolError(message.split("error: ", 1)[-1])


def _s(description):
    return {"type": "string", "description": description}


def _schema(properties, required):
    return {"type": "object", "properties": properties, "required": required,
            "additionalProperties": False}


# The knobs a sweep takes a list of: (key, JSON type, enum or None, description).
SWEEP_KNOBS = []
for _flag_name, _flag_check, _help in cli.KNOB_FLAGS:
    _key = _flag_name[2:].replace("-", "_")
    _default = engine.KNOBS[_key]
    if hasattr(_flag_check, "options"):
        _item = {"type": "string", "enum": list(_flag_check.options)}
    else:
        _item = {"type": "integer" if isinstance(_default, int) else "number"}
    SWEEP_KNOBS.append((_key, _item, "Values to try for %s%s; one value for a fixed setting."
                        % (_flag_name, "" if _default is None else " (default %s)" % _default)))

SWEEP_PROPERTIES = {
    "model": _s("Local model folder (MLX or Transformers) or Hugging Face repo id"),
    "data": _s("Folder with train.jsonl and valid.jsonl"),
    "eval": _s('Eval set: one {"id", "messages" or "prompt", "answer"} per line'),
    "out": _s("New or empty folder for the sweep"),
    "engine": {"type": "string", "enum": ["auto"] + list(engine.ENGINES),
               "description": "auto (default): MLX when mlx-lm is installed, else PyTorch"},
    "match": {"type": "string", "enum": list(MATCHES),
              "description": "exact (default): first line equals the answer; contains: the "
                             "answer anywhere; json: the output's JSON value equals the "
                             "answer's (answers are JSON text)"},
    "max_tokens": {"type": "integer", "minimum": 1, "maximum": 8192,
                   "description": "Longest answer generated (default 64)"},
    "stop_above": {"type": "number", "description": "Blow-up alarm: stop a run whose loss rises "
                   "above this many times its starting validation loss; 0 turns it off "
                   "(default 2)"},
    "alpha": {"type": "number", "description": "Significance level, 0.0001 to 0.2 (default 0.05)"},
    "mask_prompt": {"type": "boolean", "description": "Train on the answers only"},
    "grad_checkpoint": {"type": "boolean", "description": "Less memory, slower"},
    "steps_per_eval": {"type": "integer", "minimum": 1,
                       "description": "Validation loss every this many steps (default 200)"},
    "steps_per_report": {"type": "integer", "minimum": 1,
                         "description": "Training loss every this many steps (default 10)"},
}
for _key, _item, _description in SWEEP_KNOBS:
    SWEEP_PROPERTIES[_key] = {"type": "array", "items": _item, "minItems": 1,
                              "description": _description}

TOOLS = [
    {"name": "verdict", "title": "Judge run files",
     "description": "Compare runs item by item on the same eval set (tune-verdict-run/1 files) "
                    "and name a winner only when the gap is larger than the noise; with base, "
                    "also say whether each run beats the untuned model. When runs differ only "
                    "by seed, also judge each setting of the knobs over its seeds. Returns the "
                    "tune-verdict-verdict/1 object.",
     "inputSchema": _schema({
         "runs": {"type": "array", "items": {"type": "string"}, "minItems": 1,
                  "description": "Run files; two or more, or one with base"},
         "base": _s("The untuned model's run file"),
         "alpha": {"type": "number",
                   "description": "Significance level, 0.0001 to 0.2 (default 0.05)"}},
         ["runs"]),
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "engines", "title": "Installed engines",
     "description": "Which training engines are installed (mlx, torch), their library versions, "
                    "the install line for each one that is not, and what auto picks.",
     "inputSchema": _schema({}, []),
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "check_model", "title": "Check a model folder",
     "description": "Read a local model folder without loading the weights, as `tune-verdict "
                    "check` does: architecture, parameter count and bytes per dtype from the "
                    "safetensors headers, tokenizer and chat template, license, pickle files "
                    "and model code. ok is false when a finding at level problem would stop a "
                    "run.",
     "inputSchema": _schema(dict({"model": _s("Path of the local model folder")},
                                 **{key: dict(item, description=text.replace(
                                     "Values to try for", "For the memory estimate:").replace(
                                     "; one value for a fixed setting.", ""))
                                    for key, item, text in SWEEP_KNOBS
                                    if key in modelcheck.MEMORY_KNOBS},
                                 grad_checkpoint={"type": "boolean", "description":
                                                  "For the memory estimate: grad checkpointing"},
                                 hub={"type": "boolean", "description":
                                      "model is a Hugging Face repo id (ORG/NAME): check it "
                                      "without downloading the weights (uses the network)"},
                                 revision=_s("With hub: branch, tag or commit (default main)")),
                            ["model"]),
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "plan", "title": "Plan the eval set size",
     "description": "Before any training, as `tune-verdict plan` does: for each share of items "
                    "that change between two runs, the smallest gain in points the verdict's "
                    "exact paired test finds with the power asked; with gain, the items that "
                    "gain needs. Returns the tune-verdict-plan/1 object.",
     "inputSchema": _schema({
         "eval": _s("The eval file; its items are counted. Give eval or items"),
         "items": {"type": "integer", "minimum": 1, "maximum": 100000,
                   "description": "An item count, for an eval set not written yet"},
         "changed": {"type": "array", "items": {"type": "number"}, "minItems": 1,
                     "description": "Percent of items one run gets right and the other wrong, "
                                    "0.1 to 100 (default [5, 10, 20])"},
         "runs": {"type": "integer", "minimum": 1, "maximum": 10000,
                  "description": "Comparisons the verdict makes; alpha is split as Holm's "
                                 "strictest step (default 1)"},
         "alpha": {"type": "number", "description": "Significance level, 0.0001 to 0.2 "
                                                    "(default 0.05)"},
         "power": {"type": "number", "description": "Chance of finding the gain, 0.5 to 0.99 "
                                                    "(default 0.8)"},
         "gain": {"type": "number", "description": "A gain in points, 0.1 to 100: also give "
                                                   "the items it needs"}}, []),
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "start_sweep", "title": "Start a sweep",
     "description": "Check a sweep as `tune-verdict sweep` does, then start it in the "
                    "background and return at once with the planned runs. It scores the "
                    "untuned model, trains and scores one run per combination of the knob "
                    "values, and ends with the verdict. Input it refuses is reported, and "
                    "nothing is started or written.",
     "inputSchema": _schema(SWEEP_PROPERTIES, ["model", "data", "eval", "out"]),
     "annotations": {"readOnlyHint": False, "destructiveHint": False,
                     "idempotentHint": False, "openWorldHint": True}},
    {"name": "sweep_status", "title": "Follow a sweep",
     "description": "A sweep folder's state (tune-verdict-board/1): each run's status (done, "
                    "training, stopped, failed), score, last losses and knobs, and the verdict "
                    "so far or, once finished, the sweep's own. For a sweep this server "
                    "started, also whether its process is still running.",
     "inputSchema": _schema({"out": _s("The sweep folder"),
                             "losses": {"type": "boolean",
                                        "description": "Include every loss report (default: "
                                                       "the last of each kind)"}}, ["out"]),
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
    {"name": "stop_sweep", "title": "Stop a sweep or an export",
     "description": "Stop a sweep or an export this server started and is still running; its "
                    "folder and what it finished so far are kept. Refuses any other folder.",
     "inputSchema": _schema({"out": _s("The folder given to start_sweep or start_export")},
                            ["out"]),
     "annotations": {"readOnlyHint": False, "destructiveHint": True,
                     "idempotentHint": True, "openWorldHint": False}},
    {"name": "start_export", "title": "Export a sweep's pick",
     "description": "Check an export as `tune-verdict export` does, then start it in the "
                    "background and return at once. It fuses the run's adapter into its base "
                    "model (for a sweep folder, the run its verdict recommends), scores the "
                    "result on the run's eval items and compares it with the run item by item. "
                    "Input it refuses is reported, and nothing is started or written.",
     "inputSchema": _schema({"folder": _s("A sweep folder or a run folder"),
                             "eval": _s("The eval file the run was scored on"),
                             "out": _s("New or empty folder for model/, score/ and export.json"),
                             "dequantize": {"type": "boolean", "description":
                                            "MLX: write the fused model unquantized"}},
                            ["folder", "eval", "out"]),
     "annotations": {"readOnlyHint": False, "destructiveHint": False,
                     "idempotentHint": False, "openWorldHint": False}},
    {"name": "export_status", "title": "Follow an export",
     "description": "An export's stage (fusing, scoring, done, failed or stopped) and, once done, "
                    "its tune-verdict-export/1 result: both scores, identical answers, the items "
                    "better each way, the paired test's p and differs. For an export this server "
                    "started, also whether its process is still running.",
     "inputSchema": _schema({"out": _s("The folder given to start_export")}, ["out"]),
     "annotations": {"readOnlyHint": True, "openWorldHint": False}},
]
NAMES = [tool["name"] for tool in TOOLS]


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def end_group(process):
    """End a sweep started in its own session, and its training process with it: SIGTERM to the
    process group, SIGKILL to whatever is left after STOP_WAIT seconds. Windows has no such
    signals and ends the whole job at once."""
    if os.name == "nt":
        windows.end(process, STOP_WAIT)
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + STOP_WAIT
        while time.monotonic() < deadline:
            if process.poll() is not None and not _group_alive(process.pid):
                return
            time.sleep(0.1)


class Server:
    """The tools, and the sweeps this server started (by resolved folder)."""

    def __init__(self):
        self.sweeps = {}
        self.legacy = None  # the revision an initialize request selected

    # verdict
    def verdict(self, args):
        _check(args, ("runs", "base", "alpha"))
        runs = args.get("runs")
        if not isinstance(runs, list) or not runs:
            raise ToolError("argument runs: a non-empty list of run files is required")
        files = [_text({"runs": r}, "runs") for r in runs]
        base = _text(args, "base", required=False)
        alpha = _number(args, "alpha")
        if alpha is not None and not 0.0001 <= alpha <= 0.2:
            raise ToolError("argument alpha: 0.0001 to 0.2")
        try:
            return decide([cli.load_run(f) for f in files],
                          base=cli.load_run(base) if base else None,
                          alpha=0.05 if alpha is None else alpha)
        except InputError as exc:
            raise ToolError(str(exc))

    # plan
    def plan(self, args):
        _check(args, ("eval", "items", "changed", "runs", "alpha", "power", "gain"))
        argv = ["plan"]
        if "eval" in args:
            argv.append("--eval=" + _text(args, "eval"))
        for key in ("items", "runs", "alpha", "power", "gain"):
            if key in args:
                value = args[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ToolError("argument %s: a number is required" % key)
                argv.append("--%s=%r" % (key, value))
        if "changed" in args:
            values = args["changed"]
            if not isinstance(values, list) or not values or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
                raise ToolError("argument changed: a non-empty list of numbers is required")
            argv.append("--changed=" + ",".join("%r" % v for v in values))
        parsed = _parse(argv)
        from . import plan
        try:
            return cli.plan_of(parsed)
        except (plan.PlanError, EvalError) as exc:
            raise ToolError(str(exc))

    # check_model
    def check_model(self, args):
        _check(args, ("model", "hub", "revision") + modelcheck.MEMORY_KNOBS)
        argv = ["check"] + (["--hub"] if _flag(args, "hub") else [])
        if "revision" in args:
            argv.append("--revision=" + _text(args, "revision"))
        for key in modelcheck.MEMORY_KNOBS:
            if key == "grad_checkpoint":
                if _flag(args, key):
                    argv.append("--grad-checkpoint")
            elif key in args:
                value = args[key]
                if isinstance(value, bool) or not isinstance(
                        value, str if key == "fine_tune_type" else int):
                    raise ToolError("argument %s: %s" % (key, "a string is required"
                                    if key == "fine_tune_type" else "an integer is required"))
                argv.append("--%s=%s" % (key.replace("_", "-"), value))
        parsed = _parse(argv + ["--", _text(args, "model")])
        knobs = {k: getattr(parsed, k) for k in modelcheck.MEMORY_KNOBS}
        try:
            if parsed.revision != "main" and not parsed.hub:
                raise modelcheck.CheckError("argument revision: only with hub")
            from . import hub
            source = hub.Hub(parsed.folder, parsed.revision) if parsed.hub else None
            return modelcheck.check(parsed.folder, knobs, source)
        except modelcheck.CheckError as exc:
            raise ToolError(str(exc))

    # engines
    def engines(self, args):
        _check(args, ())
        rows = []
        for name, (_, modules, install, refused) in engine.ENGINES.items():
            versions = {}
            for module in modules:
                try:
                    versions[module] = metadata.version(module.replace("_", "-"))
                except metadata.PackageNotFoundError:
                    versions[module] = None
            rows.append({"name": name, "installed": engine.available(name), "versions": versions,
                         "install": install,
                         "refuses": {k.replace("_", "-"): list(v) for k, v in refused.items()}})
        try:
            auto = engine.choose("auto")
        except engine.EngineError:
            auto = None
        return {"engines": rows, "auto": auto}

    # start_sweep
    def argv(self, args):
        """The `tune-verdict sweep` command line for these arguments, after the CLI's checks."""
        _check(args, SWEEP_PROPERTIES)
        argv = ["sweep", "--json"]
        for key in ("model", "data", "eval", "out"):
            argv.append("--%s=%s" % (key, _text(args, key)))
        for key in ("engine", "match"):
            if key in args:
                argv.append("--%s=%s" % (key, _text(args, key)))
        for key in ("max_tokens", "stop_above", "alpha", "steps_per_eval", "steps_per_report"):
            if _number(args, key) is not None:
                argv.append("--%s=%r" % (key.replace("_", "-"), args[key]))
        for key in ("mask_prompt", "grad_checkpoint"):
            if _flag(args, key):
                argv.append("--" + key.replace("_", "-"))
        for key, item, _ in SWEEP_KNOBS:
            if key not in args:
                continue
            values = args[key]
            if not isinstance(values, list) or not values:
                raise ToolError("argument %s: a non-empty list of values is required" % key)
            for value in values:
                wanted = str if item["type"] == "string" else (int, float)
                if isinstance(value, bool) or not isinstance(value, wanted):
                    raise ToolError("argument %s: %s values are required" % (key, item["type"]))
            argv.append("--%s=%s" % (key.replace("_", "-"),
                                     ",".join(v if isinstance(v, str) else repr(v)
                                              for v in values)))
        return argv, _parse(argv)

    def start_sweep(self, args):
        argv, parsed = self.argv(args)
        try:
            named, _, _, engine_name = sweep.plan(parsed.model, parsed.eval, parsed.data,
                                                  parsed.out, cli.sweep_values(parsed),
                                                  parsed.engine, parsed.match)
        except (sweep.SweepError, engine.EngineError, EvalError) as exc:
            raise ToolError(str(exc))
        out = str(Path(parsed.out).resolve())
        process, log = self._start(argv, out, "sweep")
        return {"out": out, "engine": engine_name, "runs": ["base"] + [n for n, _ in named],
                "pid": process.pid, "log": log}

    def _start(self, argv, out, kind):
        """Run `tune-verdict ARGV` in the background in its own session, logged to a file."""
        handle, log = tempfile.mkstemp(prefix="tune-verdict-%s-" % kind, suffix=".log")
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")  # the log's
        package_root = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(p for p in (package_root, env.get("PYTHONPATH")) if p)
        with os.fdopen(handle, "w") as stderr:
            options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
                       "stderr": stderr, "env": env}
            command = [sys.executable, "-m", "tune_verdict"] + argv
            if os.name == "nt":
                process = windows.start(command, **options)
            else:
                process = subprocess.Popen(command, start_new_session=True, **options)
        self.sweeps[out] = {"process": process, "log": log, "stopped": False, "kind": kind}
        return process, log

    # sweep_status
    def _process(self, out):
        entry = self.sweeps.get(out)
        if entry is None:
            return None
        code = entry["process"].poll()
        found = {"pid": entry["process"].pid, "running": code is None, "exit_code": code,
                 "stopped": entry["stopped"], "log": entry["log"]}
        if code not in (None, 0, 1) and not entry["stopped"]:
            with open(entry["log"], encoding="utf-8", errors="replace") as handle:
                found["log_tail"] = handle.read().splitlines()[-LOG_LINES:]
        return found

    def sweep_status(self, args):
        _check(args, ("out", "losses"))
        out = _text(args, "out")
        losses = _flag(args, "losses")
        key = str(Path(out).resolve())
        folder = Path(out)
        if self.sweeps.get(key, {}).get("kind") == "export":
            raise ToolError("%s: an export; follow it with export_status" % key)
        if folder.is_dir() and board.run_folders(folder):
            found = board.state(folder)
        elif key in self.sweeps:  # started, and still scoring the base
            found = {"format": board.BOARD_FORMAT, "folder": folder.name, "finished": False,
                     "final": False, "verdict": None, "verdict_error": None, "runs": []}
        elif not folder.is_dir():
            raise ToolError("%s: not a folder" % out)
        else:
            raise ToolError("%s: no runs in it; give a sweep folder" % out)
        if not losses:
            for row in found["runs"]:
                for kind in ("train", "val"):
                    points = row.pop(kind)
                    row["last_" + kind] = points[-1] if points else None
        found["process"] = self._process(key)
        return found

    # stop_sweep
    def stop_sweep(self, args):
        _check(args, ("out",))
        key = str(Path(_text(args, "out")).resolve())
        entry = self.sweeps.get(key)
        if entry is None:
            raise ToolError("%s: not a sweep or export this server started; stop it where it "
                            "was started" % key)
        process = entry["process"]
        if process.poll() is None:
            entry["stopped"] = True
            end_group(process)
        return {"out": key, "process": self._process(key)}

    # start_export
    def start_export(self, args):
        _check(args, ("folder", "eval", "out", "dequantize"))
        argv = ["export", "--json", "--eval=" + _text(args, "eval"),
                "--out=" + _text(args, "out")]
        if _flag(args, "dequantize"):
            argv.append("--dequantize")
        argv += ["--", _text(args, "folder")]
        parsed = _parse(argv)
        try:
            folder, _, run, engine_name = export.prepare(parsed.folder, parsed.eval, parsed.out,
                                                         parsed.dequantize)
        except (export.ExportError, engine.EngineError, EvalError) as exc:
            raise ToolError(str(exc))
        out = str(Path(parsed.out).resolve())
        process, log = self._start(argv, out, "export")
        return {"out": out, "run": run.get("run"), "run_folder": str(folder.resolve()),
                "engine": engine_name, "pid": process.pid, "log": log}

    # export_status
    def export_status(self, args):
        _check(args, ("out",))
        folder = Path(_text(args, "out"))
        key = str(folder.resolve())
        entry = self.sweeps.get(key)
        if entry is not None and entry["kind"] != "export":
            raise ToolError("%s: a sweep; follow it with sweep_status" % key)
        result_file = folder / "export.json"
        result = None
        if result_file.is_file():
            try:
                with open(result_file, encoding="utf-8") as handle:
                    result = json.load(handle)
            except (OSError, ValueError):
                result = None
        if entry is None and result is None:
            raise ToolError("%s: no export.json in it, and not an export this server started"
                            % key)
        process = self._process(key)
        if result is not None:
            stage = "done"
        elif process["running"]:
            stage = "scoring" if (folder / "model" / "config.json").is_file() else "fusing"
        elif process["stopped"]:
            stage = "stopped"
        else:
            stage = "failed"
            if "log_tail" not in process:
                with open(entry["log"], encoding="utf-8", errors="replace") as handle:
                    process["log_tail"] = handle.read().splitlines()[-LOG_LINES:]
        return {"out": key, "stage": stage, "result": result, "process": process}

    def call(self, name, args):
        if name not in NAMES:
            raise ProtocolError(-32602, "unknown tool: %s" % name)
        return getattr(self, name)({} if args is None else args)


# --- protocol ---------------------------------------------------------------------------------

def dumps(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _modern_version(params):
    """The request's 2026-07-28 protocol version, or None for a request without one."""
    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    version = meta.get(META + "protocolVersion")
    if version is None:
        return None
    if not isinstance(meta.get(META + "clientCapabilities"), dict):
        raise ProtocolError(-32602, "_meta needs %sclientCapabilities" % META)
    if version not in MODERN:
        raise ProtocolError(-32022, "Unsupported protocol version",
                            {"supported": list(MODERN), "requested": version})
    return version


def _tool_result(server, params):
    name = params.get("name")
    if not isinstance(name, str):
        raise ProtocolError(-32602, "tools/call needs a tool name")
    try:
        value = server.call(name, params.get("arguments"))
    except ToolError as exc:
        return {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    return {"content": [{"type": "text", "text": dumps(value)}], "structuredContent": value,
            "isError": False}


def _result(server, method, params, modern):
    if method == "tools/list":
        if params.get("cursor") is not None:
            raise ProtocolError(-32602, "invalid cursor")
        result = {"tools": TOOLS}
        if modern:
            result.update(ttlMs=TTL_MS, cacheScope="public")
        return result
    if method == "tools/call":
        return _tool_result(server, params)
    if method == "server/discover" and modern:
        return {"supportedVersions": list(MODERN), "capabilities": {"tools": {}},
                "instructions": INSTRUCTIONS, "ttlMs": TTL_MS, "cacheScope": "public",
                "_meta": {META + "serverInfo": {"name": "tune-verdict", "version": __version__}}}
    if method == "ping" and not modern:
        return {}
    raise ProtocolError(-32601, "method not found: %s" % method)


def handle(server, msg):
    """The reply to one JSON-RPC message, or None for a notification."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return {"jsonrpc": "2.0", "id": None,
                "error": {"code": -32600, "message": "invalid request"}}
    if "id" not in msg:
        return None
    mid, method = msg["id"], msg.get("method")
    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
    try:
        if method == "initialize":
            asked = params.get("protocolVersion")
            server.legacy = asked if asked in LEGACY else LEGACY[0]
            result = {"protocolVersion": server.legacy, "capabilities": {"tools": {}},
                      "serverInfo": {"name": "tune-verdict", "version": __version__},
                      "instructions": INSTRUCTIONS}
        else:
            modern = _modern_version(params) is not None
            if not modern and server.legacy is None:
                raise ProtocolError(-32602, "no protocol version: give %sprotocolVersion in "
                                            "_meta (supported: %s), or open with initialize"
                                    % (META, ", ".join(MODERN)))
            result = _result(server, method, params, modern)
            if modern:
                result["resultType"] = "complete"
    except ProtocolError as exc:
        error = {"code": exc.code, "message": str(exc)}
        if exc.data is not None:
            error["data"] = exc.data
        return {"jsonrpc": "2.0", "id": mid, "error": error}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def serve(server, stdin, stdout):
    """Answer one JSON-RPC message per input line until the end of input."""
    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            reply = handle(server, json.loads(line))
        except ValueError as exc:
            reply = {"jsonrpc": "2.0", "id": None,
                     "error": {"code": -32700, "message": "parse error: %s" % exc}}
        if reply is not None:
            stdout.write(dumps(reply) + "\n")
            stdout.flush()
