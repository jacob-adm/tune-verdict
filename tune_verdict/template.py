# SPDX-License-Identifier: Apache-2.0
"""tune-verdict template: does the chat template in a GGUF give the model another prompt than its
original's template, and does that change the answers? Both are served by llama.cpp's
llama-server, one after the other, so the prompts are the ones the model really gets."""
import contextlib
import difflib
import itertools
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from . import evalset, export, served

FORMAT = "tune-verdict-template/1"
START = 600  # seconds for llama-server to load the model
MAX_TEMPLATE = 4 * 1024 * 1024
SIDES = ("embedded", "other")
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy


class TemplateError(export.ExportError):
    """Input the command refuses, or a llama-server that does not run."""


GGUF_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
GGUF_STRING, GGUF_ARRAY = 8, 9
GGUF_KEY = "tokenizer.chat_template"


def gguf_templates(path):
    """The chat templates in a GGUF's metadata, by name; the unnamed one is "default"."""
    found = {}
    try:
        with open(path, "rb") as handle:
            size = os.fstat(handle.fileno()).st_size

            def take(count):
                data = handle.read(count)
                if len(data) != count:
                    raise ValueError
                return data

            def number(count):
                return int.from_bytes(take(count), "little")

            def skip(count):
                if count > size - handle.tell():
                    raise ValueError
                handle.seek(count, os.SEEK_CUR)

            def pass_over(kind):
                if kind == GGUF_STRING:
                    skip(number(8))
                elif kind == GGUF_ARRAY:
                    inner, count = number(4), number(8)
                    if inner in GGUF_SIZES:
                        skip(GGUF_SIZES[inner] * count)
                    else:
                        for _ in range(count):
                            pass_over(inner)
                else:
                    skip(GGUF_SIZES[kind])

            if take(4) != b"GGUF" or number(4) not in (2, 3):
                raise ValueError
            number(8)  # tensors
            for _ in range(number(8)):
                length = number(8)
                if length > 65535:
                    raise ValueError
                key, kind = take(length).decode("utf-8"), number(4)
                if kind == GGUF_STRING and (key == GGUF_KEY or key.startswith(GGUF_KEY + ".")):
                    length = number(8)
                    if length > MAX_TEMPLATE:
                        raise ValueError
                    found[key[len(GGUF_KEY) + 1:] or "default"] = take(length).decode("utf-8")
                else:
                    pass_over(kind)
    except OSError:
        raise TemplateError("%s: cannot be read" % path)
    except (ValueError, KeyError, RecursionError):
        raise TemplateError("%s: not a GGUF file this command can read" % path)
    return {name: text for name, text in found.items() if text.strip()}


def read_templates(path):
    """The templates at PATH, by name: a template file, or a model folder's chat_template.jinja
    (with additional_chat_templates/NAME.jinja), chat_template.json or tokenizer_config.json, in
    the order Transformers reads them."""
    path = Path(path)
    names = ("chat_template.jinja", "chat_template.json", "tokenizer_config.json")
    files = [path / n for n in names if (path / n).is_file()] if path.is_dir() else [path]
    if path.is_dir() and files and files[0].name == names[0]:
        named = path / "additional_chat_templates"
        found = {f.stem: read_templates(f)["default"] for f in sorted(named.glob("*.jinja"))}
        return dict(found, **read_templates(files[0]))
    for file in files:
        try:
            with open(file, "rb") as handle:
                data = handle.read(MAX_TEMPLATE + 1)
        except OSError:
            raise TemplateError("%s: cannot be read" % file)
        if len(data) > MAX_TEMPLATE:
            raise TemplateError("%s: larger than %d MiB" % (file, MAX_TEMPLATE >> 20))
        try:
            found = data.decode("utf-8")
            if file.suffix == ".json":
                found = json.loads(found)
                found = found.get("chat_template") if isinstance(found, dict) else None
        except ValueError:
            raise TemplateError("%s: not UTF-8 text%s" % (
                file, " holding JSON" if file.suffix == ".json" else ""))
        if isinstance(found, list):  # several named templates
            found = {t.get("name"): t.get("template") for t in found
                     if isinstance(t, dict) and isinstance(t.get("name"), str)}
        else:
            found = {"default": found}
        found = {n: t for n, t in found.items() if isinstance(t, str) and t.strip()}
        if found:
            return found
    raise TemplateError("%s: no chat template found" % path)


def choose(templates, items, path):
    """The one template the ITEMS go through: tool_use, where there is one, when they have tools.
    llama-server takes a single template from outside the GGUF, so a mix is refused."""
    with_tools = sum(1 for i in items if "tools" in i)
    if "tool_use" in templates and with_tools:
        if with_tools < len(items) and "default" in templates:
            raise TemplateError("%s has one template for items with tools and one for the others; "
                                "put the two kinds of item in separate eval files" % path)
        return templates["tool_use"]
    if "default" not in templates:
        raise TemplateError("%s: no default chat template" % path)
    return templates["default"]


def load_items(path, match):
    """The eval items, all of which must go through a chat template."""
    try:
        items = evalset.load(path, tools=True)
        evalset.check(items, match, path)
    except evalset.EvalError as exc:
        raise TemplateError(str(exc))
    for item in items:
        if "messages" not in item:
            raise TemplateError("%s: item %s has a \"prompt\", which no chat template touches; "
                                "give \"messages\"" % (path, item["id"]))
    return items


class LlamaServer(served.OpenAI):
    """One llama-server on a free port of 127.0.0.1, with the GGUF's template or another."""

    label = "llama-server"

    def _open(self, request):
        return DIRECT.open(request, timeout=served.TIMEOUT)

    def __init__(self, program, gguf, ctx_size, folder, template=None):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        super().__init__("127.0.0.1:%d" % port)
        self.room = None
        self.name = "tune-verdict-" + secrets.token_hex(8)
        self.log = Path(folder) / (self.name + ".log")
        argv = [program, "--model", str(gguf), "--host", "127.0.0.1", "--port", str(port),
                "--alias", self.name, "--parallel", "1", "--ctx-size", str(ctx_size), "--jinja"]
        if template is not None:
            file = Path(folder) / (self.name + ".jinja")
            file.write_bytes(template.encode("utf-8"))
            argv += ["--chat-template-file", str(file)]
        # llama-server reads LLAMA_ARG_* too; a template or key set there would change the test.
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("LLAMA_ARG_") and k != "LLAMA_API_KEY"}
        with open(self.log, "wb") as log:
            try:
                self.process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log,
                                                stderr=subprocess.STDOUT, env=env)
            except OSError as exc:
                raise TemplateError("%s: cannot be started (%s)" % (program, exc.strerror))
        try:
            self._wait()
        except BaseException:
            self.stop()
            raise

    def _wait(self):
        """Wait until this very server answers: the alias is random, so another server that took
        the port cannot pass for it."""
        end = time.monotonic() + START
        while time.monotonic() < end:
            if self.process.poll() is not None:
                raise TemplateError("llama-server stopped (exit %d): %s" % (
                    self.process.returncode, self._last_words()))
            try:
                self._call(self.root + "/health")
                listed = self._call(self.url + "/models").get("data") or []
            except served.ServedError:
                time.sleep(0.2)
                continue
            if any(m.get("id") == self.name for m in listed):
                return
            raise TemplateError("another server answers on %s" % self.root)
        raise TemplateError("llama-server did not load the model in %d seconds" % START)

    def _last_words(self):
        lines = self.log.read_bytes()[-20000:].decode("utf-8", "replace").splitlines()
        errors = [l for l in lines if "error" in l.lower() or "failed" in l.lower()]
        return json.dumps(" / ".join((errors or lines)[-3:])[:600])

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def prompt(self, item):
        """(prompt, None) as the server builds it for ITEM, or (None, reason) when the template
        refuses the conversation."""
        body = {"messages": item["messages"]}
        if "tools" in item:
            body["tools"] = item["tools"]
        try:
            text = self._call(self.root + "/apply-template", body).get("prompt")
        except served.Refused as exc:
            return None, exc.reason
        if not isinstance(text, str):
            raise TemplateError("llama-server gave no prompt; it is too old for this command")
        return text, None

    def check_length(self, item, prompt):
        """Refuse an item whose prompt leaves no room for an answer, before any is scored."""
        room = (self._call(self.root + "/props").get("default_generation_settings") or {}).get(
            "n_ctx") if self.room is None else self.room
        self.room = room
        used = len(self._call(self.root + "/tokenize", {
            "content": prompt, "add_special": True, "parse_special": True}).get("tokens") or [])
        if room and used >= room:
            raise TemplateError("item %s: its prompt has %d tokens and the context %d; raise "
                                "--ctx-size or leave the item out" % (item["id"], used, room))

    def ask(self, item, max_tokens):
        """The greedy reply to ITEM: {"text", "calls", "cut", "error"}. An error is the server's
        reason for giving no reply, such as a tool call it could not read."""
        body = {"model": self.name, "messages": item["messages"], "temperature": 0, "seed": 0,
                "max_tokens": max_tokens, "frequency_penalty": 0, "presence_penalty": 0,
                "repeat_penalty": 1.0, "cache_prompt": False, "stream": False}
        if "tools" in item:
            body["tools"] = item["tools"]
        try:
            choice = served._first(self._call(self.url + "/chat/completions", body))
        except served.Refused as exc:
            return {"text": "", "calls": [], "cut": False, "error": exc.reason}
        message = choice.get("message") or {}
        calls = [c.get("function") or {} for c in message.get("tool_calls") or []]
        return {"text": message.get("content") or "",
                "calls": [{"name": c.get("name"), "arguments": c.get("arguments")} for c in calls],
                "cut": choice.get("finish_reason") == "length", "error": None}


def _score(item, reply, match):
    if reply is None or reply["error"]:  # no answer
        return 0
    if "call" in item:
        return evalset.score_call(reply["calls"], item["call"])
    return evalset.score(reply["text"], item["answer"], match)


def _diff(a, b):
    """The lines that differ between two prompts, - for the embedded template and + for the
    other, each block under its @@ line."""
    lines = difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="", n=0)
    return list(lines)[2:]


def _on_path(name):
    """NAME from the folders on PATH. On Windows shutil.which would take one from the current
    folder first, which can be a downloaded model's."""
    if os.name != "nt":
        return shutil.which(name)
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        file = os.path.join(folder.strip('"'), name + ".exe")
        if os.path.isabs(file) and os.path.isfile(file):
            return file
    return None


@contextlib.contextmanager
def _ending_cleanly():
    """Turn SIGTERM and SIGHUP (on Windows, Ctrl-Break) into an exception, so that llama-server
    and the temporary folder do not outlive a command that is told to stop."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def leave(number, frame):
        raise SystemExit(128 + number)

    # A signal that is ignored stays ignored: that is how nohup keeps a command running.
    names = ("SIGTERM", "SIGBREAK" if os.name == "nt" else "SIGHUP")
    before = {n: signal.signal(n, leave) for n in (getattr(signal, name) for name in names)
              if signal.getsignal(n) == signal.SIG_DFL}
    try:
        yield
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def compare(gguf, against, eval_path, match="exact", max_tokens=2048, ctx_size=8192,
            program=None, report=lambda line: None):
    """Returns the tune-verdict-template/1 object."""
    items = load_items(eval_path, match)
    embedded = gguf_templates(gguf)
    if not embedded:
        raise TemplateError("%s holds no chat template, so llama-server uses a built-in one that "
                            "may not suit the model; serve it with --chat-template-file" % gguf)
    other = choose(read_templates(against), items, against)
    result = {"format": FORMAT, "gguf": str(gguf), "against": str(against),
              "eval": str(eval_path), "match": match, "max_tokens": max_tokens,
              "ctx_size": ctx_size, "items": len(items), "same_template": False,
              "prompts_differ": 0, "refused_embedded": 0, "refused_other": 0,
              "first_difference": None, "scored": False, "differs": False}
    if {t.rstrip("\n") for t in embedded.values()} == {other.rstrip("\n")}:
        return dict(result, same_template=True)
    found = shutil.which(program) if program else _on_path("llama-server")
    if not found:
        raise TemplateError("%s not found; install llama.cpp or give --llama-server PATH"
                            % (program or "llama-server"))
    replies = {}
    with _ending_cleanly(), tempfile.TemporaryDirectory(
            prefix="tune-verdict-") as folder:
        @contextlib.contextmanager
        def serving(side):
            server = LlamaServer(found, gguf, ctx_size, folder,
                                 other if side == "other" else None)
            try:
                yield server
            finally:
                server.stop()

        report("Asking llama-server for the %d prompts with each template." % len(items))
        with serving("embedded") as server:
            prompts = {"embedded": {i["id"]: server.prompt(i) for i in items}}
        with serving("other") as server:
            prompts["other"] = {i["id"]: server.prompt(i) for i in items}
            refused = {s: [i["id"] for i in items if prompts[s][i["id"]][0] is None]
                       for s in SIDES}
            both = set(refused["embedded"]) & set(refused["other"])
            if len(both) == len(items):
                raise TemplateError("both templates refuse every item: %s" % json.dumps(
                    prompts["embedded"][items[0]["id"]][1]))
            differ = [i["id"] for i in items if i["id"] not in both
                      and prompts["embedded"][i["id"]][0] != prompts["other"][i["id"]][0]]

            # The server also reads tool calls out of a reply by the template, so the same prompt
            # does not mean the same result for an item with tools: those are always scored.
            twice = [i for i in items if i["id"] in set(differ)
                     or "tools" in i and i["id"] not in both]
            for item in items if twice else []:
                for side in SIDES:
                    if prompts[side][item["id"]][0] is not None:
                        server.check_length(item, prompts[side][item["id"]][0])

            def answer(side, wanted):
                report("Scoring %d items with the %s template." % (len(wanted), side))
                return {i["id"]: None if prompts[side][i["id"]][0] is None
                        else server.ask(i, max_tokens) for i in wanted}

            if twice:
                replies["other"] = answer("other", items)
        if twice:
            with serving("embedded") as server:
                replies["embedded"] = dict(replies["other"], **answer("embedded", twice))
    result.update({"prompts_differ": len(differ), "refused_embedded": len(refused["embedded"]),
                   "refused_other": len(refused["other"]), "scored": bool(twice)})
    if differ:
        first = differ[0]
        a, b = (prompts[s][first] for s in SIDES)
        result["first_difference"] = {
            "id": first, "embedded_prompt": a[0], "other_prompt": b[0],
            "embedded_refusal": a[1], "other_refusal": b[1],
            "lines": _diff(a[0], b[0]) if None not in (a[0], b[0]) else []}
    if not twice:
        return result
    answered = [r for s in SIDES for r in replies[s].values() if r]
    if all(r["error"] for r in answered):
        raise TemplateError("llama-server answered no item: %s" % json.dumps(answered[0]["error"]))
    scores = {s: {i["id"]: _score(i, replies[s][i["id"]], match) for i in items} for s in SIDES}
    texts = {s: {i: json.dumps(r, sort_keys=True) for i, r in replies[s].items()} for s in SIDES}
    paired = export.compare(scores["embedded"], scores["other"], texts["embedded"],
                            texts["other"], other="other")
    for old, new in (("score_run", "score_embedded"), ("better_in_run", "better_in_embedded")):
        paired[new] = paired.pop(old)
    result.update(paired)
    for s in SIDES:
        result["cut_" + s] = sum(1 for r in replies[s].values() if r and r["cut"])
        result["failed_" + s] = sum(1 for r in replies[s].values() if r and r["error"])
    result["changed"] = [
        {"id": i, "embedded_reply": replies["embedded"][i], "other_reply": replies["other"][i],
         "embedded_score": scores["embedded"][i], "other_score": scores["other"][i]}
        for i in texts["other"] if texts["embedded"][i] != texts["other"][i]]
    return result


def _short(value, size=160):
    text = json.dumps(value)
    return text if len(text) <= size else text[:size] + "..."


def _alike(a, b):
    return sum(1 for _ in itertools.takewhile(lambda p: p[0] == p[1], zip(a, b)))


def _shown(lines):
    """Differing lines for the report. A long line starts shortly before the point where it
    leaves the most similar line of the other side in its block, so the difference is in view."""
    out, block = [], []
    for line in lines + ["@@"]:
        if not line.startswith("@@"):
            block.append((line[0], line[1:]))
            continue
        for sign, text in block:
            start = 0
            if len(text) > 120:
                start = max([_alike(text, t) for s, t in block if s != sign] or [0]) - 40
            out.append("  %s %s%s" % (sign, "..." if start > 0 else "",
                                      _short(text[max(0, start):])))
        block = []
    return out


def _said(reply):
    if reply is None:
        return "refused by the template"
    if reply["error"]:
        return "no answer, " + _short(reply["error"])
    return "calls " + _short(reply["calls"]) if reply["calls"] else _short(reply["text"])


def render(result):
    """The comparison as text. Prompts and replies are untrusted, so they are shown as JSON."""
    n = result["items"]
    lines = ["Compared the chat template in %s with %s on %d items, as llama-server builds the "
             "prompts." % (result["gguf"], result["against"], n)]
    for side in SIDES:
        if result["refused_" + side]:
            lines.append("The %s template refuses %d of the %d items." % (
                side, result["refused_" + side], n))
    if result["same_template"]:
        return "The chat template in %s is the one in %s. Nothing was run.\n" % (
            result["gguf"], result["against"])
    if not result["prompts_differ"]:
        lines.append("The prompts match on every item both templates accept.")
        if not result["scored"]:
            lines.append("The answers were not scored.")
            return "\n".join(lines) + "\n"
        lines.append("Items with tools were scored all the same: llama-server also reads tool "
                     "calls by the template.")
    else:
        first = result["first_difference"]
        lines.append("The prompts differ on %d of %d items. First, item %s (- embedded, + other):"
                     % (result["prompts_differ"], n, first["id"]))
        for side in SIDES:
            if first[side + "_refusal"]:
                lines.append("  the %s template refuses it: %s" % (
                    side, _short(first[side + "_refusal"])))
        shown = _shown(first["lines"])
        lines += shown[:10]
        if len(shown) > 10:
            lines.append("  and %d more lines (--json has both prompts)."
                         % (len(shown) - 10))
    lines.append("Right: embedded %d, other %d of %d. Better with the embedded template on %d "
                 "items, with the other on %d; %s p = %.3g." % (
                     round(result["score_embedded"] * n), round(result["score_other"] * n), n,
                     result["better_in_embedded"], result["better_in_other"], result["test"],
                     result["p"]))
    if result["failed_embedded"] or result["failed_other"]:
        lines.append("No answer from llama-server, counted as wrong: embedded %d, other %d."
                     % (result["failed_embedded"], result["failed_other"]))
    if result["cut_embedded"] or result["cut_other"]:
        lines.append("Cut off before the end: embedded %d, other %d. Raise --max-tokens (%d), or "
                     "--ctx-size (%d) when the prompt and the answer fill it." % (
                         result["cut_embedded"], result["cut_other"], result["max_tokens"],
                         result["ctx_size"]))
    if not result["differs"]:
        lines.append("No difference in score beyond the noise. That does not show the templates "
                     "are equally good; more items may separate them.")
    elif result["score_other"] > result["score_embedded"]:
        lines.append("The other template scores better beyond the noise. To serve with it: "
                     "llama-server --chat-template-file FILE")
    else:
        lines.append("The embedded template scores better beyond the noise.")
    moved = [r for r in result["changed"] if r["embedded_score"] != r["other_score"]]
    for row in moved[:served.SHOWN]:
        lines.append("  %s: embedded %s, other %s" % (row["id"], _said(row["embedded_reply"]),
                                                       _said(row["other_reply"])))
    if len(moved) > served.SHOWN:
        lines.append("  and %d more items that only one gets right (--json lists them all)."
                     % (len(moved) - served.SHOWN))
    return "\n".join(lines) + "\n"
