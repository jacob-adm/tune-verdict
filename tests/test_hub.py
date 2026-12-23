# SPDX-License-Identifier: Apache-2.0
"""tune-verdict check --hub: a repo checked from the Hub's answers, against a Hub on 127.0.0.1."""
import json
import os
import re
import shutil
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

try:
    from fixtures import call
    from test_check import ONE, Folder
    from test_mcp import tool
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import call
    from tests.test_check import ONE, Folder
    from tests.test_mcp import tool
from tune_verdict import hub, mcp, modelcheck

SHA = "0123456789abcdef0123456789abcdef01234567"
SECRET = "test-token-not-real"


class Server(ThreadingHTTPServer):
    daemon_threads = True


class FakeHub:
    """The API record and the files of one repo, org/model, at commit SHA. Safetensors files are
    sent by a redirect to a second server, as huggingface.co sends them to its CDN. Both record
    what they were asked."""

    def __init__(self, folder):
        self.files = {p.name: p.read_bytes() for p in Path(folder).iterdir() if p.is_file()}
        self.gated, self.api_status, self.api_headers, self.ignore_range = False, None, {}, False
        self.card = {"license": "apache-2.0"}
        self.seen = []  # (server, path, Authorization, Range)
        self.api = self._serve("hub")
        self.cdn = self._serve("cdn")
        self.endpoint = "http://127.0.0.1:%d" % self.api.server_address[1]

    def _serve(self, role):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                fake.seen.append((role, self.path, self.headers.get("Authorization"),
                                  self.headers.get("Range")))
                (fake.on_cdn if role == "cdn" else fake.on_hub)(self)

        server = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05},
                         daemon=True).start()
        return server

    def close(self):
        for server in (self.api, self.cdn):
            server.shutdown()
            server.server_close()

    def send(self, handler, status, body=b"", headers=None):
        handler.send_response(status)
        for key, value in (headers or {}).items():
            handler.send_header(key, value)
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    def on_hub(self, handler):
        if handler.path.startswith("/api/models/org/model/revision/"):
            if self.api_status:
                return self.send(handler, self.api_status, b"{}", self.api_headers)
            record = {"sha": SHA, "gated": self.gated, "cardData": self.card,
                      "siblings": [{"rfilename": n} for n in sorted(self.files)]
                      + [{"rfilename": "onnx/model.onnx"}], "safetensors": {"total": 632}}
            return self.send(handler, 200, json.dumps(record).encode())
        found = re.match(r"^/org/model/resolve/([^/]+)/(.+)$", handler.path)
        if not found or found.group(2) not in self.files:
            return self.send(handler, 404)
        if self.gated and handler.headers.get("Authorization") != "Bearer " + SECRET:
            return self.send(handler, 401)
        if found.group(2).endswith(".safetensors"):
            cdn = "http://127.0.0.1:%d/blob/%s" % (self.cdn.server_address[1], found.group(2))
            return self.send(handler, 302, headers={"Location": cdn})
        self.send(handler, 200, self.files[found.group(2)])

    def on_cdn(self, handler):
        name = handler.path.rsplit("/", 1)[-1]
        if name == "huge.safetensors":  # 4 GiB, sent whatever the range asked for
            head = self.files[name]
            handler.send_response(200)
            handler.send_header("Content-Length", str(len(head) + (1 << 32)))
            handler.end_headers()
            try:
                handler.wfile.write(head)
                for _ in range(1 << 12):
                    handler.wfile.write(bytes(1 << 20))
            except OSError:
                pass
            return
        data = self.files[name]
        asked = re.match(r"bytes=(\d+)-(\d+)", handler.headers.get("Range") or "")
        if not asked or self.ignore_range:
            return self.send(handler, 200, data)
        start, end = int(asked.group(1)), min(int(asked.group(2)), len(data) - 1)
        self.send(handler, 206, data[start:end + 1],
                  {"Content-Range": "bytes %d-%d/%d" % (start, end, len(data))})


class HubTest(Folder):

    def setUp(self):
        super().setUp()
        self.model()
        self.fake = None
        for key in ("HF_TOKEN", "HF_ENDPOINT", "HF_HOME", "HF_TOKEN_PATH"):
            if key in os.environ:
                self.addCleanup(os.environ.__setitem__, key, os.environ.pop(key))
        home = tempfile.mkdtemp(prefix="tune-verdict-hf-home-")
        self.addCleanup(shutil.rmtree, home, True)
        os.environ["HF_HOME"] = home  # no token file
        self.addCleanup(os.environ.pop, "HF_HOME", None)

    def start(self):
        self.fake = FakeHub(self.dir)
        self.addCleanup(self.fake.close)
        os.environ["HF_ENDPOINT"] = self.fake.endpoint
        self.addCleanup(os.environ.pop, "HF_ENDPOINT", None)
        return self.fake

    def from_hub(self, secret=None, **knobs):
        source = hub.Hub("org/model", secret=secret if secret is not None else "")
        return modelcheck.check("org/model", dict({"layers": 1}, **knobs), source)

    def test_a_repo_reads_as_its_folder(self):
        local = modelcheck.check(str(self.dir), {"layers": 1})
        self.start()
        remote = self.from_hub()
        for key in ("architecture", "weights", "memory", "ok"):
            self.assertEqual(remote[key], local[key], key)
        self.assertEqual(remote["tokenizer"]["chat_template"], "chat_template.jinja")
        self.assertEqual(remote["license"]["id"], "apache-2.0")
        self.assertEqual(remote["source"], {"hub": "org/model", "revision": SHA,
                                            "endpoint": self.fake.endpoint, "gated": False,
                                            "hub_parameters": 632})
        self.assertIn("tokenizer-not-read", self.codes(remote, "note"))
        files = [path for _, path, _, _ in self.fake.seen if "/resolve/" in path]
        self.assertTrue(files)
        self.assertTrue(all("/resolve/%s/" % SHA in path for path in files), files)
        self.assertNotIn("/org/model/resolve/%s/tokenizer.json" % SHA, files)

    def test_only_the_header_is_asked_for_and_read(self):
        self.start()
        self.from_hub()
        ranges = [r for role, _, _, r in self.fake.seen if role == "cdn"]
        self.assertEqual(ranges, ["bytes=0-65535"])
        # A header longer than the first range takes a second range for the rest.
        big = modelcheck.read_header(self.dir / "model.safetensors")
        blob = json.dumps(dict({"__metadata__": {"note": "x" * 70000}},
                               **{n: {"dtype": d, "shape": s, "data_offsets": [0, b]}
                                  for n, (d, s, b, _) in list(big.items())[:1]})).encode()
        self.fake.files["model.safetensors"] = (len(blob).to_bytes(8, "little") + blob
                                                + bytes(256))
        self.fake.seen.clear()
        hub.Hub("org/model", secret="").header("model.safetensors")
        ranges = [r for role, _, _, r in self.fake.seen if role == "cdn"]
        self.assertEqual(ranges, ["bytes=0-65535", "bytes=65536-%d" % (8 + len(blob) - 1)])

    def test_a_server_that_ignores_the_range_is_read_no_further(self):
        fake = self.start()
        fake.files["huge.safetensors"] = fake.files["model.safetensors"][:8 + int.from_bytes(
            fake.files["model.safetensors"][:8], "little")]
        started = time.monotonic()
        tensors = hub.Hub("org/model", secret="").header("huge.safetensors")
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(len(tensors), 11)

    def test_the_token_stays_with_the_hub(self):
        self.start()
        self.from_hub(secret=SECRET)
        sent = {(role, auth) for role, _, auth, _ in self.fake.seen}
        self.assertIn(("hub", "Bearer " + SECRET), sent)
        self.assertEqual({auth for role, auth in sent if role == "cdn"}, {None})

    def test_the_token_comes_from_the_environment_or_the_token_file(self):
        self.assertIsNone(hub.token())
        Path(os.environ["HF_HOME"], "token").write_text(SECRET + "\n")
        self.assertEqual(hub.token(), SECRET)
        os.environ["HF_TOKEN"] = "from-env"
        self.addCleanup(os.environ.pop, "HF_TOKEN", None)
        self.assertEqual(hub.token(), "from-env")

    def test_a_gated_repo_says_what_to_do(self):
        fake = self.start()
        fake.gated = "manual"
        code, out, _ = call("check", "--hub", *ONE, "org/model")
        self.assertEqual(code, 1)
        self.assertIn("problem  gated-repo: The repo is gated (manual): ask for access on its "
                      "page at %s/org/model, then set HF_TOKEN" % fake.endpoint, out)
        self.assertTrue(self.from_hub(secret=SECRET)["ok"])

    def test_failures_are_errors(self):
        fake = self.start()
        for status, headers, said in (
                (401, {}, "org/model: not found on %s, or private" % fake.endpoint),
                (404, {}, "org/model: not found on"),
                (429, {"RateLimit": '"api";r=0;t=42'}, "rate limit reached; try again in 42 s")):
            with self.subTest(status):
                fake.api_status, fake.api_headers = status, headers
                code, out, err = call("check", "--hub", "org/model")
                self.assertEqual((code, out), (2, ""))
                self.assertIn(said, err)
        for bad in ("org", "org/../model", "-x/y", "org/model/extra"):
            with self.subTest(bad):
                self.assertEqual(call("check", "--hub", "--", bad)[0], 2)

    def test_no_network_without_hub(self):
        fake = self.start()
        code, _, err = call("check", "org/model")
        self.assertEqual(code, 2)
        self.assertIn("org/model is not a folder", err)
        self.assertEqual(call("check", "--revision", "v1", str(self.dir))[0], 2)
        self.assertEqual(fake.seen, [])

    def test_mcp_checks_a_repo_as_the_command_does(self):
        self.start()
        code, out, _ = call("check", "--json", "--hub", *ONE, "org/model")
        called = tool(mcp.Server(), "check_model", {"model": "org/model", "hub": True,
                                                    "layers": 1})
        self.assertFalse(called["isError"])
        self.assertEqual(called["structuredContent"], json.loads(out))
        refused = tool(mcp.Server(), "check_model", {"model": str(self.dir), "revision": "v1"})
        self.assertTrue(refused["isError"])


@unittest.skipUnless(os.environ.get("TUNE_VERDICT_HUB_LIVE") == "1",
                     "needs TUNE_VERDICT_HUB_LIVE=1 (reads a public repo on huggingface.co)")
class LiveHubTest(unittest.TestCase):

    def test_a_public_repo_counts_as_the_hub_does(self):
        home = tempfile.mkdtemp(prefix="tune-verdict-hf-home-")
        self.addCleanup(shutil.rmtree, home, True)
        source = hub.Hub("HuggingFaceTB/SmolLM2-135M-Instruct", endpoint=hub.ENDPOINT, secret="")
        result = modelcheck.check("HuggingFaceTB/SmolLM2-135M-Instruct", None, source)
        self.assertRegex(result["source"]["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(result["weights"]["parameters"], result["source"]["hub_parameters"])
        self.assertEqual(result["weights"]["parameters"], 134515008)
        self.assertTrue(result["ok"])


if __name__ == "__main__":
    unittest.main()
