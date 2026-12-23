# SPDX-License-Identifier: Apache-2.0
"""A Hugging Face repo as a source for tune-verdict check: its file list and card from the API,
its small files read whole and its safetensors headers read by range, at one commit."""
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import __version__
from .modelcheck import CheckError, JSON_CAP, header_length, header_tensors

ENDPOINT = "https://huggingface.co"
REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
REVISION = re.compile(r"^[A-Za-z0-9_.-][A-Za-z0-9_./-]*$")
FIRST = 64 * 1024  # the first range of a safetensors file; most headers fit in it
TIMEOUT = 30
LOOPBACK = ("127.0.0.1", "localhost", "::1")


class HubError(CheckError):
    """The repo cannot be checked: not found, not allowed, rate limited or unreachable."""


def token():
    """The Hugging Face token: HF_TOKEN, else the file huggingface_hub writes; None without one."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache",
                                                     "huggingface")
    path = Path(os.environ.get("HF_TOKEN_PATH") or os.path.join(home, "token"))
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


class Hub:
    """A Hugging Face model repo at the commit its REVISION resolves to."""
    reads_tokenizer = False  # tokenizer.json can be tens of megabytes; it is not fetched

    def __init__(self, repo, revision="main", endpoint=None, secret=None):
        if not REPO.match(repo) or ".." in repo:
            raise HubError("%s is not a Hugging Face repo id (ORG/NAME)" % repo)
        if not REVISION.match(revision) or ".." in revision:
            raise HubError("%s is not a revision (a branch, tag or commit)" % revision)
        self.repo = repo
        self.endpoint = (endpoint or os.environ.get("HF_ENDPOINT") or ENDPOINT).rstrip("/")
        parts = urllib.parse.urlsplit(self.endpoint)
        if parts.scheme not in ("https", "http") or not parts.hostname:
            raise HubError("HF_ENDPOINT %s is not an http(s) address" % self.endpoint)
        secret = token() if secret is None else secret
        # The token goes only over https, or to this machine, and never on a redirect.
        self.secret = secret if parts.scheme == "https" or parts.hostname in LOOPBACK else None
        info = self._json("/api/models/%s/revision/%s" % (
            repo, urllib.parse.quote(revision, safe="")), JSON_CAP, missing=True)
        if not isinstance(info, dict) or not isinstance(info.get("sha"), str):
            raise HubError("%s: the Hub's answer has no commit" % repo)
        self.sha = info["sha"]
        self.files = sorted(s["rfilename"] for s in info.get("siblings") or []
                            if isinstance(s, dict) and isinstance(s.get("rfilename"), str)
                            and "/" not in s["rfilename"])
        card = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
        self._card = {k: str(card[k]) if not isinstance(card[k], list) else str(card[k][0])
                      for k in ("license", "license_name", "license_link") if card.get(k)}
        counted = info.get("safetensors") if isinstance(info.get("safetensors"), dict) else {}
        self.about = {"hub": repo, "revision": self.sha, "endpoint": self.endpoint,
                      "gated": info.get("gated", False),
                      "hub_parameters": counted.get("total")}
        self.denied = None
        if info.get("gated") and "config.json" in self.files:
            try:
                self.json("config.json")
            except HubError as exc:
                if getattr(exc, "status", None) in (401, 403):
                    self.denied = (
                        "The repo is gated (%s): ask for access on its page at %s/%s, then set "
                        "HF_TOKEN to a token of the account that has it."
                        % (info["gated"], self.endpoint, repo))
                else:
                    raise

    # --- what the check reads ----------------------------------------------------------------

    def json(self, name):
        if name not in self.files:
            return None
        return self._json(self._file(name), JSON_CAP)

    def header(self, name):
        raw, size = self._read(self._file(name), FIRST, start=0)
        length = header_length(raw, size)
        if 8 + length > len(raw):
            more, _ = self._read(self._file(name), 8 + length - len(raw), start=len(raw))
            raw += more
        return header_tensors(raw[8:8 + length], length, size)

    def card(self):
        return dict(self._card)

    # --- HTTP ---------------------------------------------------------------------------------

    def _file(self, name):
        return "/%s/resolve/%s/%s" % (self.repo, self.sha, urllib.parse.quote(name))

    def _json(self, path, cap, missing=False):
        raw, _ = self._read(path, cap + 1, missing=missing)
        if len(raw) > cap:
            raise HubError("%s: larger than %d MiB" % (path.rsplit("/", 1)[-1], cap >> 20))
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise HubError("%s: not JSON" % path.rsplit("/", 1)[-1])

    def _read(self, path, limit, start=None, missing=False):
        """At most LIMIT bytes of PATH (from START with a range request), and the file's size."""
        request = urllib.request.Request(self.endpoint + path,
                                         headers={"User-Agent": "tune-verdict/" + __version__})
        if self.secret:
            request.add_unredirected_header("Authorization", "Bearer " + self.secret)
        if start is not None:
            request.add_header("Range", "bytes=%d-%d" % (start, start + limit - 1))
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                if start is not None and response.status != 206 and start:
                    raise HubError("%s: the server did not answer the range request" % path)
                raw = response.read(limit)
                total = response.headers.get("Content-Range", "").rpartition("/")[2]
                size = int(total) if total.isdigit() else int(
                    response.headers.get("Content-Length") or len(raw))
        except urllib.error.HTTPError as exc:
            error = self._refused(exc, path, missing)
            exc.close()
            raise error
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise HubError("%s: %s" % (self.endpoint, getattr(exc, "reason", exc)))
        return raw, size

    def _refused(self, exc, path, missing):
        status = exc.code
        if status == 429:
            wait = re.search(r"\bt=(\d+)", exc.headers.get("RateLimit", "") or "")
            error = HubError("%s rate limit reached%s" % (
                self.endpoint, "; try again in %s s" % wait.group(1) if wait else ""))
        elif missing and status in (401, 403, 404):
            error = HubError("%s: not found on %s, or private and not open to %s" % (
                self.repo, self.endpoint, "this token" if self.secret else "a request without "
                "a token (set HF_TOKEN)"))
        elif status in (401, 403):
            error = HubError("%s: access refused (HTTP %d)" % (path.rsplit("/", 1)[-1], status))
        else:
            error = HubError("%s: HTTP %d from %s" % (path.rsplit("/", 1)[-1], status,
                                                       self.endpoint))
        error.status = status
        return error
