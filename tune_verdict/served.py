# SPDX-License-Identifier: Apache-2.0
"""tune-verdict compare: score a run's eval items through a model a server serves (Ollama, or an
OpenAI-compatible server such as LM Studio or llama-server) and compare the answers with the
run's, item by item."""
import json
import os
import urllib.error
import urllib.parse
import urllib.request

from . import __version__, evalset, export

COMPARE_FORMAT = "tune-verdict-compare/1"
OLLAMA_HOST = "127.0.0.1:11434"
OPENAI_HOST = "127.0.0.1:1234"  # LM Studio's server
TIMEOUT = 600  # seconds for one answer: the first one loads the model
SHOWN = 5  # changed items the text report lists
MAX_REPLY = 16 * 1024 * 1024  # bytes of one reply; an answer to one item is far smaller


class ServedError(export.ExportError):
    """The server cannot be reached, or does not have the model."""


def host_url(host, default, port):
    """The base URL for HOST (else DEFAULT): no scheme means http, no port means PORT."""
    host = (host or default).strip().rstrip("/")
    if "://" not in host:
        host = "http://" + host
    parts = urllib.parse.urlsplit(host)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ServedError("%s: not a server address (give host:port or an http URL)" % host)
    netloc = parts.netloc if parts.port else "%s:%d" % (parts.netloc, port)
    return "%s://%s%s" % (parts.scheme, netloc, parts.path)


class Refused(ServedError):
    """The server answered with an HTTP error; REASON is what it said."""

    def __init__(self, message, reason):
        super().__init__(message)
        self.reason = str(reason)


class Server:
    """JSON over HTTP to one server."""

    label = "the server"

    def _open(self, request):
        return urllib.request.urlopen(request, timeout=TIMEOUT)

    def _call(self, url, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(url, data, {
            "Content-Type": "application/json", "User-Agent": "tune-verdict/" + __version__})
        try:
            with self._open(request) as answer:
                raw = answer.read(MAX_REPLY + 1)
        except urllib.error.HTTPError as exc:
            with exc:
                try:
                    reason = json.loads(exc.read(MAX_REPLY + 1)).get("error") or exc.reason
                except (ValueError, AttributeError):
                    reason = exc.reason
            if isinstance(reason, dict):
                reason = reason.get("message") or json.dumps(reason)
            raise Refused("%s at %s: %s" % (self.label, self.url, reason), reason)
        except (urllib.error.URLError, OSError) as exc:
            raise ServedError("cannot reach %s at %s (%s)" % (
                self.label, self.url, getattr(exc, "reason", exc)))
        if len(raw) > MAX_REPLY:
            raise ServedError("%s at %s: a reply larger than %d MiB" % (
                self.label, self.url, MAX_REPLY >> 20))
        try:
            return json.loads(raw)
        except ValueError:
            raise ServedError("%s at %s: an answer that is not JSON" % (self.label, self.url))


class Ollama(Server):
    """The parts of Ollama's API that compare uses."""

    label = "Ollama"

    def __init__(self, host=None):
        self.url = host_url(host or os.environ.get("OLLAMA_HOST"), OLLAMA_HOST, 11434)

    def model(self, name):
        """The model NAME as Ollama lists it: name, digest, format and quantization."""
        version = self._call(self.url + "/api/version").get("version")
        wanted = {name, name + ":latest"} if ":" not in name else {name}
        for entry in self._call(self.url + "/api/tags").get("models") or []:
            if entry.get("name") in wanted or entry.get("model") in wanted:
                details = entry.get("details") or {}
                return {"runtime": "ollama", "host": self.url, "version": version,
                        "model": entry.get("name"), "digest": entry.get("digest"),
                        "format": details.get("format"),
                        "quantization": details.get("quantization_level")}
        raise ServedError("Ollama at %s has no model %s (see `ollama list`)" % (self.url, name))

    def answer(self, model, item, max_tokens):
        """The model's greedy answer to one eval item: chat items through Ollama's chat template,
        prompt items raw, as the engines score them."""
        options = {"temperature": 0, "repeat_penalty": 1.0, "seed": 0, "num_predict": max_tokens}
        if "messages" in item:
            body = {"model": model, "messages": item["messages"], "stream": False,
                    "options": options}
            return (self._call(self.url + "/api/chat", body).get("message") or {}).get(
                "content", "")
        body = {"model": model, "prompt": item["prompt"], "raw": True, "stream": False,
                "options": options}
        return self._call(self.url + "/api/generate", body).get("response", "")


class OpenAI(Server):
    """An OpenAI-compatible server, such as LM Studio or llama.cpp's llama-server."""

    label = "the OpenAI-compatible server"

    def __init__(self, host=None):
        url = host_url(host, OPENAI_HOST, 1234)
        self.root = url[:-3] if url.endswith("/v1") else url
        self.url = self.root + "/v1"

    def _lmstudio(self, name):
        """What LM Studio's own model list says about NAME, or {} from any other server."""
        try:
            listed = self._call(self.root + "/api/v1/models").get("models") or []
        except ServedError:
            return {}
        for entry in listed if isinstance(listed, list) else []:
            names = {entry.get("key"), "%s/%s" % (entry.get("publisher"), entry.get("key"))}
            names.update(i.get("id") for i in entry.get("loaded_instances") or [])
            if name in names:
                quantization = entry.get("quantization") or {}
                return {"format": entry.get("format"), "quantization": quantization.get("name"),
                        "lmstudio_key": "%s/%s" % (entry.get("publisher"), entry.get("key"))}
        return {}

    def model(self, name):
        """The model NAME as the server lists it, with LM Studio's details when it is LM Studio."""
        listed = [m.get("id") for m in self._call(self.url + "/models").get("data") or []]
        if name not in listed:
            raise ServedError("the OpenAI-compatible server at %s does not list model %s (it "
                              "lists: %s)" % (self.url, name,
                                              ", ".join(map(str, listed)) or "none"))
        found = {"runtime": "openai", "host": self.url, "version": None, "model": name,
                 "digest": None, "format": None, "quantization": None}
        found.update(self._lmstudio(name))
        return found

    def answer(self, model, item, max_tokens):
        """The model's greedy answer to one eval item: chat items through the server's chat
        template, prompt items as a plain completion."""
        body = {"model": model, "temperature": 0, "seed": 0, "max_tokens": max_tokens,
                "frequency_penalty": 0, "presence_penalty": 0, "repeat_penalty": 1.0,
                "stream": False}
        if "messages" in item:
            choice = _first(self._call(self.url + "/chat/completions",
                                       dict(body, messages=item["messages"])))
            return (choice.get("message") or {}).get("content") or ""
        choice = _first(self._call(self.url + "/completions", dict(body, prompt=item["prompt"])))
        return choice.get("text") or ""


def _first(answer):
    choices = answer.get("choices") or [{}]
    return choices[0] if isinstance(choices[0], dict) else {}


def compare(path, eval_path, server, model):
    """Score the run at PATH (or a sweep's pick) through MODEL on SERVER and compare it with the
    run. Returns the tune-verdict-compare/1 object."""
    folder, job, run = export.pick(path, adapter=False)
    items = export.items_of(run, eval_path)
    served = server.model(model)
    match, max_tokens = run.get("match", "exact"), job.get("max_tokens", 64)
    texts, scores = {}, {}
    for item in items:
        texts[item["id"]] = server.answer(served["model"], item, max_tokens)
        scores[item["id"]] = evalset.score(texts[item["id"]], item["answer"], match)
    outputs = export._outputs(folder / "outputs.jsonl")
    result = {"format": COMPARE_FORMAT, "run": run.get("run"), "run_folder": str(folder),
              "base_model": job.get("model"), "engine": job.get("engine"), "eval": str(eval_path),
              "match": match, "max_tokens": max_tokens, "served": served}
    result.update(export.compare(run["scores"], scores, outputs, texts, other="served"))
    result["changed"] = [
        {"id": i, "run_output": outputs.get(i), "served_output": texts[i],
         "run_score": run["scores"][i], "served_score": scores[i]}
        for i in sorted(run["scores"])
        if run["scores"][i] != scores[i] or (i in outputs and outputs[i] != texts[i])]
    return result


def render(result):
    """The comparison as text."""
    binary = result["test"] == "exact McNemar"
    pct = (lambda v: "%.1f%%" % (v * 100)) if binary else (lambda v: "%.3f" % v)
    served = result["served"]
    if served["runtime"] == "ollama":
        where, who = "Ollama %s" % served["version"], "Ollama"
    else:
        where, who = "the OpenAI-compatible server", "the server"
    Who = who[0].upper() + who[1:]
    facts = [served[k] for k in ("format", "quantization") if served.get(k)]
    if served.get("digest"):
        facts.append("digest " + served["digest"][:12])
    lines = ["Compared %s with %s on %s at %s%s." % (
                 result["run"], served["model"], where, served["host"],
                 " (%s)" % ", ".join(facts) if facts else ""),
             "Score on %d items: run %s, %s %s. Identical answers: %d of %d." % (
                 result["items"], pct(result["score_run"]), who, pct(result["score_served"]),
                 result["identical_answers"], result["answers_compared"]),
             "Better in the run on %d items, in %s's copy on %d; %s p = %.3g." % (
                 result["better_in_run"], who, result["better_in_served"], result["test"],
                 result["p"])]
    if result["differs"]:
        lines.append("%s's copy differs from the run beyond the noise: it is not the model the "
                     "verdict judged." % Who)
    else:
        lines.append("%s's copy answers like the run: no difference beyond the noise." % Who)
    for row in result["changed"][:SHOWN]:
        lines.append("  %s: run %s, %s %s" % (row["id"], json.dumps(row["run_output"]), who,
                                              json.dumps(row["served_output"])))
    if len(result["changed"]) > SHOWN:
        lines.append("  and %d more changed items (--json lists them all)."
                     % (len(result["changed"]) - SHOWN))
    return "\n".join(lines) + "\n"
