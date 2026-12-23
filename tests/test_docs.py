# SPDX-License-Identifier: Apache-2.0
"""The documentation says what the command does: the example, the fields and the links."""
import json
import os
import re
import unittest

try:
    from fixtures import BASE, ROOT, RUNS, call
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import BASE, ROOT, RUNS, call
from tune_verdict import cli, mcp

PAGES = ("README.md", "CONTRIBUTING.md", "SECURITY.md", "docs/commands.md", "docs/AGENTS.md",
         "docs/limitations-and-security.md", "docs/other-tools.md", "docs/mcp.md", "demo/README.md")


def page(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as handle:
        return handle.read()


class DocsTest(unittest.TestCase):

    def test_readme_example_is_what_the_command_prints(self):
        block = re.search(r"```console\n\$ tune-verdict verdict (.*?)\n(.*?)```", page("README.md"),
                          re.S)
        self.assertEqual(block.group(1),
                         "--base tests/data/study/base.json tests/data/study/r*.json")
        code, out, _ = call("verdict", "--base", BASE, *RUNS)
        self.assertEqual(code, 1)
        self.assertEqual(block.group(2), out)

    def test_commands_page_names_every_output_field(self):
        result = json.loads(call("verdict", "--json", "--base", BASE, *RUNS)[1])
        text = page("docs/commands.md")
        keys = set(result) | {k for r in result["runs"] for k in r}
        keys |= {k for r in result["runs"] for k in r.get("vs_best", {})}
        keys |= {k for r in result["runs"] for k in r.get("vs_base", {})}
        keys |= {"mean_difference"}
        for key in sorted(keys):
            self.assertIn("`%s`" % key, text, key)

    def test_every_run_flag_is_documented(self):
        text = page("docs/commands.md")
        sub = next(a for a in cli.parser()._actions if a.dest == "command")
        for command in ("run", "sweep", "serve"):
            for action in sub.choices[command]._actions:
                for flag in action.option_strings:
                    if flag.startswith("--") and flag != "--help":
                        self.assertIn("`%s" % flag, text, flag)

    def test_readme_lists_every_command(self):
        listed = page("README.md").split("\n## What it does\n", 1)[1].split("\n## ", 1)[0]
        commands = re.findall(r"^\s*tune-verdict (\w+)", cli.USAGE, re.M)
        self.assertGreater(len(commands), 5)
        for command in commands:
            self.assertIn("`%s`" % command, listed, command)

    def test_readme_opens_with_the_demo(self):
        opening = page("README.md").split("\n## ", 1)[0]
        images = [i for i in re.findall(r"!\[[^\]]+\]\(([^)]+)\)", opening) if ":" not in i]
        self.assertEqual(images, ["docs/screenshots/board.gif"])
        for image in images:
            self.assertTrue(os.path.isfile(os.path.join(ROOT, image)), image)
        block = re.compile(r"```sh\n(.*?)```", re.S)
        self.assertEqual(block.search(opening).group(1), block.search(page("demo/README.md")).group(1))

    def test_pip_installs_into_a_virtual_environment(self):
        for name, start in (("README.md", ""), ("README.md", "\n## Install\n"),
                            ("demo/README.md", "")):
            text = page(name).split(start, 1)[1] if start else page(name)
            lines = re.search(r"```sh\n(.*?)```", text, re.S).group(1).splitlines()
            venv = next(i for i, l in enumerate(lines) if "-m venv .venv" in l)
            pip = next(i for i, l in enumerate(lines) if "-m pip install" in l)
            self.assertLess(venv, pip, (name, start))
            for line in lines:
                if line.startswith("tune-verdict ") or " tune-verdict serve" in line:
                    self.assertTrue(line.startswith("tune-verdict sweep") or
                                    line.startswith(". .venv/bin/activate && "), line)

    def test_usage_line_matches(self):
        self.assertIn(cli.USAGE.splitlines()[0], page("docs/commands.md"))

    def test_every_mcp_tool_and_argument_is_documented(self):
        text = page("docs/mcp.md")
        for item in mcp.TOOLS:
            self.assertIn("### %s\n" % item["name"], text)
            for argument in item["inputSchema"]["properties"]:
                self.assertIn("`%s`" % argument, text, (item["name"], argument))

    def test_relative_links_resolve(self):
        for name in PAGES:
            folder = os.path.dirname(os.path.join(ROOT, name))
            for target in re.findall(r"\]\(([^)#:]+)\)", page(name)):
                self.assertTrue(os.path.exists(os.path.join(folder, target)), (name, target))


if __name__ == "__main__":
    unittest.main()
