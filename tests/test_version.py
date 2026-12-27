# SPDX-License-Identifier: Apache-2.0
"""One version everywhere: pyproject.toml, the package, --version and the MCP server."""
import contextlib
import io
import os
import tomllib
import unittest

try:
    from fixtures import ROOT, call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call
from tune_verdict import __version__, mcp


class VersionTest(unittest.TestCase):

    def test_every_place_names_the_same_version(self):
        with open(os.path.join(ROOT, "pyproject.toml"), "rb") as handle:
            built = tomllib.load(handle)["project"]["version"]
        self.assertEqual(__version__, built)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as caught:
            call("--version")
        self.assertEqual(caught.exception.code, 0)
        self.assertEqual(out.getvalue().strip(), "tune-verdict " + built)
        found = mcp.handle(mcp.Server(), {"jsonrpc": "2.0", "id": 1, "method": "server/discover",
                                          "params": {"_meta": {
                                              "io.modelcontextprotocol/protocolVersion":
                                                  "2026-07-28",
                                              "io.modelcontextprotocol/clientCapabilities": {}}}})
        info = found["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]
        self.assertEqual(info, {"name": "tune-verdict", "version": built})

    def test_this_is_0_7_0(self):
        self.assertEqual(__version__, "0.7.0")


if __name__ == "__main__":
    unittest.main()
