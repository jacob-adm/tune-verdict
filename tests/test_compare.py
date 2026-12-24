# SPDX-License-Identifier: Apache-2.0
"""tune-verdict compare against a stand-in Ollama server on 127.0.0.1: what is sent, how the
answers are compared with the run, and what is refused."""
import contextlib
import io
import json
import os
import shutil
import socket
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

try:
    from fixtures import ROOT, call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call
from tune_verdict import served

EVAL = os.path.join(ROOT, "tests", "data", "dates", "eval.jsonl")
DIGEST = "4edad832caf1049a" + "0" * 48


def eval_items():
    with open(EVAL, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class FakeOllama:
    """Answers /api/version, /api/tags, /api/chat and /api/generate; ANSWERS maps a prompt (the
    last message's content, or the raw prompt) to the reply. Every request is recorded."""

    def __init__(self, answers, models=("tuned:latest",)):
        self.answers, self.models, self.requests = answers, models, []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                fake.requests.append((self.path, None))
                if self.path == "/api/version":
                    return self.reply(200, {"version": "0.0.0-test"})
                if self.path == "/api/tags":
                    return self.reply(200, {"models": [
                        {"name": name, "model": name, "digest": DIGEST,
                         "details": {"format": "gguf", "quantization_level": "Q4_K_M"}}
                        for name in fake.models]})
                self.reply(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((self.path, body))
                if body["model"] not in fake.models:
                    return self.reply(404, {"error": "model '%s' not found" % body["model"]})
                if self.path == "/api/chat":
                    text = fake.answers[body["messages"][-1]["content"]]
                    return self.reply(200, {"message": {"role": "assistant", "content": text}})
                if self.path == "/api/generate":
                    return self.reply(200, {"response": fake.answers[body["prompt"]]})
                self.reply(404, {"error": "not found"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.host = "127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class FakeOpenAI:
    """An OpenAI-compatible server: /v1/models, /v1/chat/completions, /v1/completions and, when
    LMSTUDIO, LM Studio's /api/v1/models. ANSWERS maps a prompt to the reply."""

    def __init__(self, answers, models=("smollm2-pick",), lmstudio=True, fail=None):
        self.answers, self.models, self.requests = answers, models, []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                fake.requests.append((self.path, None))
                if self.path == "/v1/models":
                    return self.reply(200, {"object": "list", "data": [
                        {"id": name, "object": "model"} for name in fake.models]})
                if self.path == "/api/v1/models" and lmstudio:
                    return self.reply(200, {"models": [
                        {"type": "llm", "publisher": "tune-verdict", "key": name,
                         "format": "gguf", "quantization": {"name": "Q4_K_M"},
                         "loaded_instances": []} for name in fake.models]})
                self.reply(404, {"error": {"message": "unknown route"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((self.path, body))
                if fail:
                    return self.reply(500, {"error": {"message": fail}})
                if self.path == "/v1/chat/completions":
                    text = fake.answers[body["messages"][-1]["content"]]
                    return self.reply(200, {"choices": [
                        {"index": 0, "message": {"role": "assistant", "content": text}}]})
                if self.path == "/v1/completions":
                    return self.reply(200, {"choices": [
                        {"index": 0, "text": fake.answers[body["prompt"]]}]})
                self.reply(404, {"error": {"message": "unknown route"}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.host = "127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class HugeReply:
    """Answers the first request with valid JSON padded to SIZE bytes, as a wrong or hostile
    server might, sent 1 MiB at a time. SENT counts the bytes the client took before it hung up."""

    def __init__(self, size):
        self.sent, self.done = 0, threading.Event()
        fake, chunk = self, b" " * (1 << 20)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                try:
                    while fake.sent + len(chunk) < size:
                        self.wfile.write(chunk)
                        fake.sent += len(chunk)
                    self.wfile.write(b" " * (size - fake.sent - 2) + b"{}")
                    fake.sent = size
                except OSError:  # the client stopped reading
                    pass
                finally:
                    fake.done.set()

            do_POST = do_GET

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.host = "127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class CompareTest(unittest.TestCase):
    FLAG, MODEL = "--ollama", "tuned"

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="tune-verdict-compare-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.items = eval_items()

    def run_folder(self, wrong=(), name="r4", items=None, match="exact"):
        """A finished run that answered every item right except WRONG."""
        items = items or self.items
        folder = self.dir / name
        folder.mkdir()
        (folder / "job.json").write_text(json.dumps(
            {"model": "a-model", "engine": "mlx", "train": True, "max_tokens": 12}))
        (folder / "run.json").write_text(json.dumps(
            {"run": name, "match": match,
             "scores": {i["id"]: 0 if i["id"] in wrong else 1 for i in items}}))
        with open(folder / "outputs.jsonl", "w", encoding="utf-8") as handle:
            for i in items:
                handle.write(json.dumps({"id": i["id"], "output": "nope" if i["id"] in wrong
                                         else i["answer"]}) + "\n")
        return folder

    def serve(self, answers, **kwargs):
        fake = FakeOllama(answers, **kwargs)
        self.addCleanup(fake.close)
        return fake

    def prompts(self, wrong=()):
        return {i["messages"][-1]["content"]: "nope" if i["id"] in wrong else i["answer"]
                for i in self.items}

    def compare(self, folder, fake, *more, eval_path=EVAL):
        code, out, err = call("compare", str(folder), "--eval", eval_path, self.FLAG, self.MODEL,
                              "--host", fake.host, "--json", *more)
        return code, (json.loads(out) if code in (0, 1) else None), err

    def test_a_copy_that_answers_like_the_run(self):
        fake = self.serve(self.prompts())
        code, result, err = self.compare(self.run_folder(), fake)
        self.assertEqual(code, 0, err)
        self.assertEqual((result["items"], result["identical_answers"], result["changed"],
                          result["differs"]), (len(self.items), len(self.items), [], False))
        self.assertEqual(result["served"], {
            "runtime": "ollama", "host": "http://" + fake.host, "version": "0.0.0-test",
            "model": "tuned:latest", "digest": DIGEST, "format": "gguf",
            "quantization": "Q4_K_M"})
        chats = [body for path, body in fake.requests if path == "/api/chat"]
        self.assertEqual(len(chats), len(self.items))
        self.assertEqual(chats[0]["messages"], self.items[0]["messages"])
        self.assertEqual(chats[0]["options"], {"temperature": 0, "repeat_penalty": 1.0,
                                               "seed": 0, "num_predict": 12})
        self.assertEqual((chats[0]["model"], chats[0]["stream"]), ("tuned:latest", False))

    def test_a_changed_copy_is_caught(self):
        lost = [i["id"] for i in self.items[:8]]
        fake = self.serve(self.prompts(wrong=lost))
        code, result, _ = self.compare(self.run_folder(), fake)
        self.assertEqual(code, 1)
        self.assertEqual((result["better_in_run"], result["better_in_served"], result["p"],
                          result["differs"]), (8, 0, 2 / 2 ** 8, True))
        self.assertEqual([row["id"] for row in result["changed"]], sorted(lost))
        self.assertEqual(result["changed"][0]["served_output"], "nope")
        code, text, _ = call("compare", str(self.dir / "r4"), "--eval", EVAL, self.FLAG,
                             self.MODEL, "--host", fake.host)
        self.assertEqual(code, 1)
        self.assertIn("differs from the run beyond the noise", text)
        self.assertIn("and 3 more changed items", text)

    def test_changes_both_ways_are_noise(self):
        one, other = self.items[0]["id"], self.items[1]["id"]
        fake = self.serve(self.prompts(wrong=[one]))
        code, result, _ = self.compare(self.run_folder(wrong=[other]), fake)
        self.assertEqual(code, 0)
        self.assertEqual((result["better_in_run"], result["better_in_served"], result["p"]),
                         (1, 1, 1.0))
        self.assertEqual(len(result["changed"]), 2)

    def test_a_json_run_is_scored_by_value(self):
        items = [{"id": "j%d" % n, "messages": [{"role": "user", "content": "Q%d" % n}],
                  "answer": json.dumps({"v": n, "w": [n]})} for n in range(4)]
        path = self.dir / "json.jsonl"
        path.write_text("".join(json.dumps(i) + "\n" for i in items))
        fake = self.serve({"Q%d" % n: '```json\n{"w": [%d], "v": %d}\n```' % (n, n)
                           for n in range(4)})
        code, result, err = self.compare(self.run_folder(items=items, match="json"), fake,
                                         eval_path=str(path))
        self.assertEqual(code, 0, err)
        self.assertEqual((result["match"], result["score_served"], result["identical_answers"],
                          result["better_in_run"]), ("json", 1.0, 0, 0))

    def test_prompt_items_are_sent_raw(self):
        raw = self.dir / "raw.jsonl"
        items = [{"id": "p%d" % n, "prompt": "Q%d:" % n, "answer": str(n)} for n in range(3)]
        raw.write_text("".join(json.dumps(i) + "\n" for i in items))
        fake = self.serve({i["prompt"]: i["answer"] for i in items})
        code, result, err = self.compare(self.run_folder(items=items), fake, eval_path=str(raw))
        self.assertEqual(code, 0, err)
        sent = [(path, body) for path, body in fake.requests if body]
        self.assertEqual({path for path, _ in sent}, {"/api/generate"})
        self.assertEqual((sent[0][1]["prompt"], sent[0][1]["raw"]), ("Q0:", True))

    def test_a_sweep_compares_its_pick_even_the_untuned_model(self):
        fake = self.serve(self.prompts())
        self.run_folder(name="base")
        (self.dir / "sweep.json").write_text(json.dumps(
            {"base": "base", "verdict": {"recommended": "base"}}))
        code, result, err = self.compare(self.dir, fake)
        self.assertEqual((code, result["run"]), (0, "base"), err)

    def test_an_oversized_reply_is_refused(self):
        huge = HugeReply(8 * served.MAX_REPLY)
        self.addCleanup(huge.close)
        code, _, err = call("compare", str(self.run_folder()), "--eval", EVAL, self.FLAG,
                            self.MODEL, "--host", huge.host)
        self.assertEqual(code, 2, err)
        self.assertIn("a reply larger than 16 MiB", err)
        self.assertTrue(huge.done.wait(10))
        # compare hung up after the cap: the server sent at most that plus the socket buffers.
        self.assertLess(huge.sent, 4 * served.MAX_REPLY)

    def test_what_cannot_be_compared(self):
        fake = self.serve(self.prompts())
        folder = self.run_folder()
        other = self.dir / "other.jsonl"
        other.write_text('{"id": "x", "prompt": "p", "answer": "a"}\n')
        with socket.socket() as probe:  # a port with nothing on it
            probe.bind(("127.0.0.1", 0))
            closed = "127.0.0.1:%d" % probe.getsockname()[1]
        (self.dir / "sweep.json").write_text(json.dumps({"base": "base", "verdict": {}}))
        cases = {"its item ids are not the": (folder, ("--eval", str(other))),
                 "has no model gone": (folder, ("--ollama", "gone")),
                 "cannot reach Ollama at http://" + closed: (folder, ("--host", closed)),
                 "recommends no run": (self.dir, ()),
                 "not a server address": (folder, ("--host", "ftp://x"))}
        for said, (target, flags) in cases.items():
            with self.subTest(said):
                args = {"--eval": EVAL, "--ollama": "tuned", "--host": fake.host}
                args.update(dict(zip(flags[::2], flags[1::2])))
                code, _, err = call("compare", str(target), *sum(args.items(), ()))
                self.assertEqual(code, 2, err)
                self.assertIn(said, err)

    def test_the_host_is_read_as_ollama_reads_it(self):
        self.assertEqual(served.Ollama("127.0.0.1").url, "http://127.0.0.1:11434")
        self.assertEqual(served.Ollama("http://box:8080/").url, "http://box:8080")
        with mock.patch.dict(os.environ, {"OLLAMA_HOST": "https://ollama.example"}):
            self.assertEqual(served.Ollama().url, "https://ollama.example:11434")
        with mock.patch.dict(os.environ):
            os.environ.pop("OLLAMA_HOST", None)
            self.assertEqual(served.Ollama().url, "http://127.0.0.1:11434")



class OpenAICompareTest(CompareTest):
    """compare --openai: the same comparison through an OpenAI-compatible server."""
    FLAG, MODEL = "--openai", "smollm2-pick"

    def serve(self, answers, **kwargs):
        fake = FakeOpenAI(answers, **kwargs)
        self.addCleanup(fake.close)
        return fake

    # The Ollama tests of the base class that do not depend on Ollama's own API run here too.
    test_a_copy_that_answers_like_the_run = None
    test_what_cannot_be_compared = None
    test_the_host_is_read_as_ollama_reads_it = None
    test_a_sweep_compares_its_pick_even_the_untuned_model = None

    def test_lm_studio_copy_is_compared_and_named(self):
        fake = self.serve(self.prompts())
        code, result, err = self.compare(self.run_folder(), fake)
        self.assertEqual(code, 0, err)
        self.assertEqual(result["served"], {
            "runtime": "openai", "host": "http://%s/v1" % fake.host, "version": None,
            "model": "smollm2-pick", "digest": None, "format": "gguf",
            "quantization": "Q4_K_M", "lmstudio_key": "tune-verdict/smollm2-pick"})
        chats = [body for path, body in fake.requests if path == "/v1/chat/completions"]
        self.assertEqual(len(chats), len(self.items))
        self.assertEqual(chats[0]["messages"], self.items[0]["messages"])
        sent = {k: v for k, v in chats[0].items() if k != "messages"}
        self.assertEqual(sent, {"model": "smollm2-pick", "temperature": 0, "seed": 0,
                                "max_tokens": 12, "frequency_penalty": 0,
                                "presence_penalty": 0, "repeat_penalty": 1.0, "stream": False})

    def test_a_plain_server_has_no_details(self):
        fake = self.serve(self.prompts(), lmstudio=False)
        code, result, err = call("compare", str(self.run_folder()), "--eval", EVAL, "--openai",
                                 "smollm2-pick", "--host", "http://%s/v1/" % fake.host, "--json")
        self.assertEqual(code, 0, err)
        served = json.loads(result)["served"]
        self.assertEqual((served["host"], served["format"], served["quantization"]),
                         ("http://%s/v1" % fake.host, None, None))
        self.assertNotIn("lmstudio_key", served)

    def test_prompt_items_are_sent_raw(self):
        raw = self.dir / "raw.jsonl"
        items = [{"id": "p%d" % n, "prompt": "Q%d:" % n, "answer": str(n)} for n in range(3)]
        raw.write_text("".join(json.dumps(i) + "\n" for i in items))
        fake = self.serve({i["prompt"]: i["answer"] for i in items})
        code, _, err = self.compare(self.run_folder(items=items), fake, eval_path=str(raw))
        self.assertEqual(code, 0, err)
        sent = [(path, body) for path, body in fake.requests if body]
        self.assertEqual({path for path, _ in sent}, {"/v1/completions"})
        self.assertEqual((sent[0][1]["prompt"], sent[0][1]["max_tokens"]), ("Q0:", 12))
        self.assertNotIn("messages", sent[0][1])

    def test_what_the_server_cannot_answer(self):
        folder = self.run_folder()
        fake = self.serve(self.prompts(), models=("a", "b"))
        code, _, err = self.compare(folder, fake)
        self.assertEqual(code, 2)
        self.assertIn("does not list model smollm2-pick (it lists: a, b)", err)
        broken = self.serve(self.prompts(), fail="the model crashed")
        code, _, err = self.compare(folder, broken)
        self.assertEqual(code, 2)
        self.assertIn("the model crashed", err)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            closed = "127.0.0.1:%d" % probe.getsockname()[1]
        code, _, err = call("compare", str(folder), "--eval", EVAL, "--openai", "m", "--host",
                            closed)
        self.assertEqual(code, 2)
        self.assertIn("cannot reach the OpenAI-compatible server at http://%s/v1" % closed, err)

    def test_exactly_one_server(self):
        folder = str(self.run_folder())
        for flags, said in ((("--ollama", "a", "--openai", "b"), "not allowed with argument"),
                            ((), "one of the arguments --ollama --openai is required")):
            with self.subTest(said):
                err = io.StringIO()
                with self.assertRaises(SystemExit) as stop, contextlib.redirect_stderr(err):
                    call("compare", folder, "--eval", EVAL, *flags)
                self.assertEqual(stop.exception.code, 2)
                self.assertIn(said, err.getvalue())

    def test_the_default_host_is_lm_studios(self):
        self.assertEqual(served.OpenAI().url, "http://127.0.0.1:1234/v1")
        self.assertEqual(served.OpenAI("box:8080").url, "http://box:8080/v1")


if __name__ == "__main__":
    unittest.main()
