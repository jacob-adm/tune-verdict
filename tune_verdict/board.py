# SPDX-License-Identifier: Apache-2.0
"""tune-verdict serve: a read-only page for a folder of runs, served on 127.0.0.1 only.

The page asks /api/state for everything: each run's status, knobs, score and loss reports, and
the verdict (the sweep's own, or one over the runs finished so far)."""
import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import urlsplit

from .engine import knob_record
from .verdict import InputError, decide, parse_run

BOARD_FORMAT = "tune-verdict-board/1"
MAX_FILE = 16 * 1024 * 1024
RUN_FILES = ("job.json", "run.json", "events.jsonl")
ASSETS = {"/": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; "
                               "connect-src 'self'; img-src 'self'; base-uri 'none'; "
                               "form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store"}


class BoardError(ValueError):
    """A board that cannot start, with the reason."""


def _inside(path, folder):
    try:
        return path.resolve().is_relative_to(folder.resolve())
    except OSError:
        return False


def _read(path, folder):
    """A run file's text, or None when it is missing, too large or outside FOLDER."""
    try:
        if not path.is_file() or not _inside(path, folder) or path.stat().st_size > MAX_FILE:
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _json(path, folder):
    text = _read(path, folder)
    try:
        return json.loads(text) if text is not None else None
    except ValueError:
        return None


def _events(path, folder):
    rows = []
    for line in (_read(path, folder) or "").splitlines():
        try:
            row = json.loads(line)
        except ValueError:  # a line still being written
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _number(value):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return value if ok else None


def run_folders(folder):
    """Subfolders of FOLDER that hold a run, inside it and not through a link."""
    found = []
    for path in folder.iterdir():
        if (path.is_dir() and not path.is_symlink() and _inside(path, folder)
                and any((path / name).is_file() for name in RUN_FILES)):
            found.append(path)
    return found


def _curve(events, kind, key):
    return [[e["iteration"], _number(e.get(key))] for e in events
            if e.get("event") == kind and isinstance(e.get("iteration"), int)]


def run_state(path, folder, listed):
    """One run folder as the page shows it, and its run file when it has one."""
    job = _json(path / "job.json", folder) or {}
    record = _json(path / "run.json", folder)
    events = _events(path / "events.jsonl", folder)
    stop = next((e for e in events if e.get("event") == "stopped"), None)
    row = {"folder": path.name, "run": path.name, "base": job.get("train") is False,
           "status": "training", "train": _curve(events, "train", "train_loss"),
           "val": _curve(events, "val", "val_loss")}
    if isinstance(record, dict) and isinstance(record.get("scores"), dict):
        scores = list(record["scores"].values())
        row.update(status="done", run=str(record.get("run", path.name)),
                   knobs=record.get("knobs") or {}, cost=_number(record.get("cost")),
                   right=sum(s for s in scores if _number(s) is not None), items=len(scores),
                   val_loss=_number(record.get("val_loss")),
                   seconds=_number(record.get("seconds")))
    elif stop:
        row.update(status="stopped", iteration=stop.get("iteration"), reason=stop.get("reason"))
    elif listed and listed.get("status") == "failed":
        row.update(status="failed", reason=listed.get("reason"))
    if "knobs" not in row:
        row["knobs"] = job.get("knobs") if isinstance(job.get("knobs"), dict) else {}
    return row, record if row["status"] == "done" else None


def _started(path):
    try:
        return (path / "job.json").stat().st_mtime
    except OSError:
        return float("inf")


def state(folder):
    """Everything the page shows, from the files in FOLDER."""
    folder = Path(folder)
    sweep = _json(folder / "sweep.json", folder)
    sweep = sweep if isinstance(sweep, dict) and isinstance(sweep.get("runs"), list) else None
    listed = {r.get("folder"): r for r in (sweep or {}).get("runs", []) if isinstance(r, dict)}
    order = {name: i for i, name in enumerate(listed)}
    rows, base, finished = [], None, []
    for path in sorted(run_folders(folder),
                       key=lambda p: (order.get(p.name, len(order)), _started(p), p.name)):
        row, record = run_state(path, folder, listed.get(path.name))
        rows.append(row)
        try:
            if record and row["base"]:
                base = parse_run(record, path.name)
            elif record:
                finished.append(parse_run(record, path.name))
        except InputError as exc:
            row.update(status="failed", reason=str(exc))
    rows.sort(key=lambda r: not r["base"])
    verdict, error = None, None
    if sweep and isinstance(sweep.get("verdict"), dict):
        verdict = sweep["verdict"]
    elif finished:
        try:
            stopped = [{"run": r["run"], "knobs": knob_record(r["knobs"])}
                       for r in rows if r["status"] == "stopped" and not r["base"]]
            verdict = decide(finished, base=base, stopped=stopped)
        except InputError as exc:
            error = str(exc)
    return {"format": BOARD_FORMAT, "folder": folder.name, "finished": sweep is not None,
            "final": bool(sweep and sweep.get("verdict")), "verdict": verdict,
            "verdict_error": error, "runs": rows}


class Handler(BaseHTTPRequestHandler):
    server_version = "tune-verdict"
    sys_version = ""

    def log_message(self, *args):
        pass

    def _send(self, code, body, kind, extra=None):
        self.send_response(code)
        for name, value in dict(HEADERS, **(extra or {})).items():
            self.send_header(name, value)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        port = self.server.server_address[1]
        if self.headers.get("Host") not in ("127.0.0.1:%d" % port, "localhost:%d" % port):
            return self._send(403, b"forbidden\n", "text/plain; charset=utf-8")
        path = urlsplit(self.path).path
        if path == "/api/state":
            body = json.dumps(state(self.server.folder), allow_nan=False).encode("utf-8")
            return self._send(200, body, "application/json")
        if path in ASSETS:
            name, kind = ASSETS[path]
            body = resources.files("tune_verdict").joinpath("web", name).read_bytes()
            return self._send(200, body, kind)
        return self._send(404, b"not found\n", "text/plain; charset=utf-8")

    do_HEAD = do_GET

    def _refuse(self):
        self._send(405, b"method not allowed\n", "text/plain; charset=utf-8",
                   {"Allow": "GET, HEAD"})

    do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _refuse


class Server(ThreadingHTTPServer):
    # On Windows this option would let two boards listen on one port, and either could answer.
    allow_reuse_address = os.name != "nt"


def make_server(folder, port):
    """The board's server for FOLDER on 127.0.0.1:PORT (0 picks a free port), not yet serving."""
    folder = Path(folder)
    if not folder.is_dir():
        raise BoardError("%s: not a folder" % folder)
    if not run_folders(folder):
        raise BoardError("%s: no runs in it; give a sweep folder or a folder of run folders"
                         % folder)
    try:
        server = Server(("127.0.0.1", port), Handler)
    except OSError as exc:
        raise BoardError("cannot listen on 127.0.0.1:%d (%s)" % (port, exc.strerror or exc))
    server.daemon_threads = True
    server.folder = folder.resolve()
    return server
