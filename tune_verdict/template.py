# SPDX-License-Identifier: Apache-2.0
"""tune-verdict template: does the chat template in a GGUF give the model another prompt than its
original's template, and does that change the answers? Both are served by llama.cpp's
llama-server, one after the other, so the prompts are the ones the model really gets."""
import contextlib
import difflib
import json
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from . import evalset, export, served

FORMAT = "tune-verdict-template/1"
START = 600  # seconds for llama-server to load the model
MAX_TEMPLATE = 4 * 1024 * 1024
SIDES = ("embedded", "other")


class TemplateError(export.ExportError):
    """Input the command refuses, or a llama-server that does not run."""


def read_template(path):
    """The template text at PATH: a template file, or a model folder's chat_template.jinja,
    chat_template.json or tokenizer_config.json, in the order Transformers reads them."""
    path = Path(path)
    names = ("chat_template.jinja", "chat_template.json", "tokenizer_config.json")
    if path.is_dir():
        files = [path / n for n in names if (path / n).is_file()]
    else:
        files = [path]
    for file in files:
        try:
            with open(file, "rb") as handle:
                data = handle.read(MAX_TEMPLATE + 1)
            if len(data) > MAX_TEMPLATE:
                raise TemplateError("%s: larger than %d MiB" % (file, MAX_TEMPLATE >> 20))
            text = data.decode("utf-8")
            if file.suffix == ".json":
                found = json.loads(text)
                text = found.get("chat_template") if isinstance(found, dict) else None
        except OSError:
            raise TemplateError("%s: cannot be read" % file)
        except TemplateError:
            raise
        except ValueError:
            raise TemplateError("%s: not UTF-8 text%s" % (
                file, " holding JSON" if file.suffix == ".json" else ""))
        if isinstance(text, list):  # several named templates
            text = next((t.get("template") for t in text
                         if isinstance(t, dict) and t.get("name") == "default"), None)
        if isinstance(text, str) and text.strip():
            return text
    raise TemplateError("%s: no chat template found" % path)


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

    def __init__(self, program, gguf, ctx_size, folder, template=None):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        super().__init__("127.0.0.1:%d" % port)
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

    def ask(self, item, max_tokens):
        """The greedy reply to ITEM: {"text", "calls", "cut"}."""
        body = {"model": self.name, "messages": item["messages"], "temperature": 0, "seed": 0,
                "max_tokens": max_tokens, "frequency_penalty": 0, "presence_penalty": 0,
                "repeat_penalty": 1.0, "cache_prompt": False, "stream": False}
        if "tools" in item:
            body["tools"] = item["tools"]
        try:
            choice = served._first(self._call(self.url + "/chat/completions", body))
        except served.Refused as exc:
            raise TemplateError("item %s: %s" % (item["id"], exc))
        message = choice.get("message") or {}
        calls = [c.get("function") or {} for c in message.get("tool_calls") or []]
        return {"text": message.get("content") or "",
                "calls": [{"name": c.get("name"), "arguments": c.get("arguments")} for c in calls],
                "cut": choice.get("finish_reason") == "length"}


def _score(item, reply, match):
    if reply is None:  # the template refused it, so the model never answered
        return 0
    if "call" in item:
        return evalset.score_call(reply["calls"], item["call"])
    return evalset.score(reply["text"], item["answer"], match)


def _diff(a, b):
    """The lines that differ between two prompts, - for the embedded template and + for the
    other."""
    lines = difflib.unified_diff(a.split("\n"), b.split("\n"), lineterm="", n=0)
    return [l for l in list(lines)[2:] if not l.startswith("@@")]


def compare(gguf, against, eval_path, match="exact", max_tokens=2048, ctx_size=8192,
            program=None, report=lambda line: None):
    """Returns the tune-verdict-template/1 object."""
    if not Path(gguf).is_file():
        raise TemplateError("%s: not a GGUF file" % gguf)
    with open(gguf, "rb") as handle:
        if handle.read(4) != b"GGUF":
            raise TemplateError("%s: not a GGUF file" % gguf)
    other = read_template(against)
    items = load_items(eval_path, match)
    found = shutil.which(program or "llama-server")
    if not found:
        raise TemplateError("%s not found; install llama.cpp or give --llama-server PATH"
                            % (program or "llama-server"))
    replies = {}
    with tempfile.TemporaryDirectory(prefix="tune-verdict-") as folder:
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

            def answer(side, wanted):
                report("Scoring %d items with the %s template." % (len(wanted), side))
                return {i["id"]: None if prompts[side][i["id"]][0] is None
                        else server.ask(i, max_tokens) for i in wanted}

            if differ:
                replies["other"] = answer("other", items)
        if differ:
            # The same prompt gives the same greedy answer, so only the others are asked again.
            changed = set(differ)
            with serving("embedded") as server:
                replies["embedded"] = dict(replies["other"], **answer(
                    "embedded", [i for i in items if i["id"] in changed]))
    result = {"format": FORMAT, "gguf": str(gguf), "against": str(against),
              "eval": str(eval_path), "match": match, "max_tokens": max_tokens,
              "ctx_size": ctx_size, "items": len(items), "prompts_differ": len(differ),
              "refused_embedded": len(refused["embedded"]), "refused_other": len(refused["other"]),
              "first_difference": None, "scored": bool(differ), "differs": False}
    if not differ:
        return result
    first = differ[0]
    a, b = (prompts[s][first] for s in SIDES)
    result["first_difference"] = {
        "id": first, "embedded_prompt": a[0], "other_prompt": b[0],
        "embedded_refusal": a[1], "other_refusal": b[1],
        "lines": _diff(a[0], b[0]) if None not in (a[0], b[0]) else []}
    scores = {s: {i["id"]: _score(i, replies[s][i["id"]], match) for i in items} for s in SIDES}
    texts = {s: {i: json.dumps(r, sort_keys=True) for i, r in replies[s].items()} for s in SIDES}
    paired = export.compare(scores["embedded"], scores["other"], texts["embedded"],
                            texts["other"], other="other")
    for old, new in (("score_run", "score_embedded"), ("better_in_run", "better_in_embedded")):
        paired[new] = paired.pop(old)
    result.update(paired)
    for s in SIDES:
        result["cut_" + s] = sum(1 for r in replies[s].values() if r and r["cut"])
    result["changed"] = [
        {"id": i, "embedded_reply": replies["embedded"][i], "other_reply": replies["other"][i],
         "embedded_score": scores["embedded"][i], "other_score": scores["other"][i]}
        for i in differ if texts["embedded"][i] != texts["other"][i]]
    return result


def _short(value, size=160):
    text = json.dumps(value)
    return text if len(text) <= size else text[:size] + "..."


def _said(reply):
    if reply is None:
        return "refused by the template"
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
    if not result["prompts_differ"]:
        lines.append("The prompts match on every item both templates accept, so the answers were "
                     "not scored.")
        return "\n".join(lines) + "\n"
    first = result["first_difference"]
    lines.append("The prompts differ on %d of %d items. First, item %s (- embedded, + other):" % (
        result["prompts_differ"], n, first["id"]))
    for side in SIDES:
        if first[side + "_refusal"]:
            lines.append("  the %s template refuses it: %s" % (side,
                                                               _short(first[side + "_refusal"])))
    lines += ["  %s %s" % (l[0], _short(l[1:])) for l in first["lines"][:10]]
    if len(first["lines"]) > 10:
        lines.append("  and %d more lines (--json has both prompts)." % (len(first["lines"]) - 10))
    lines.append("Right: embedded %d, other %d of %d. Better with the embedded template on %d "
                 "items, with the other on %d; %s p = %.3g." % (
                     round(result["score_embedded"] * n), round(result["score_other"] * n), n,
                     result["better_in_embedded"], result["better_in_other"], result["test"],
                     result["p"]))
    if result["cut_embedded"] or result["cut_other"]:
        lines.append("Cut off at %d tokens: embedded %d, other %d. Raise --max-tokens if the "
                     "answers were not finished." % (result["max_tokens"], result["cut_embedded"],
                                                     result["cut_other"]))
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
