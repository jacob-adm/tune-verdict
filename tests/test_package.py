# SPDX-License-Identifier: Apache-2.0
"""The source distribution carries everything its tests need."""
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest

try:
    from fixtures import ROOT
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT

BUILD = ("import sys\nfrom setuptools import build_meta\n"
         "print(build_meta.build_sdist(sys.argv[1]))\n")


class SystemsTest(unittest.TestCase):

    def test_ci_runs_exactly_the_systems_the_package_names(self):
        with open(os.path.join(ROOT, "pyproject.toml"), "rb") as handle:
            classifiers = tomllib.load(handle)["project"]["classifiers"]
        self.assertEqual(sorted(c for c in classifiers if c.startswith("Operating System ::")),
                         ["Operating System :: MacOS", "Operating System :: POSIX :: Linux"])
        with open(os.path.join(ROOT, ".github", "workflows", "test.yml"),
                  encoding="utf-8") as handle:
            matrix = re.search(r"^\s*os: \[(.*)\]$", handle.read(), re.M).group(1)
        self.assertEqual(sorted(s.strip().split("-")[0] for s in matrix.split(",")),
                         ["macos", "ubuntu"])


class WorkflowsTest(unittest.TestCase):
    """The release and suite-gate workflows are the ones the other public tools use."""

    def read(self, *parts):
        with open(os.path.join(ROOT, ".github", *parts), encoding="utf-8") as handle:
            return handle.read()

    def test_a_tag_builds_and_checks_and_publishes_only_when_enabled(self):
        release = self.read("workflows", "release.yml")
        self.assertIn('tags: ["v*"]', release)
        self.assertIn('test "v$version" = "$GITHUB_REF_NAME"', release)
        self.assertIn("twine check --strict", release)
        self.assertIn("if: vars.PUBLISH_TO_PYPI == 'true'", release)
        self.assertIn("environment: pypi", release)

    def test_pull_requests_run_the_pinned_suite_gate(self):
        gate = self.read("workflows", "suite-gate.yml")
        self.assertRegex(gate, r"uses: jacob-adm/suite-gate@[0-9a-f]{40} # v0\.9\.0\n")
        self.assertIn("rules: .github/suite-gate-rules.json", gate)
        self.assertEqual(json.loads(self.read("suite-gate-rules.json"))["format"], "gate-rules/1")


class EngineVersionsTest(unittest.TestCase):
    """The engine extras install only the release series that were tested, as the README says."""

    NAMES = {"mlx-lm": "mlx-lm", "mlx": "mlx", "torch": "PyTorch", "transformers": "Transformers",
             "peft": "PEFT", "trl": "TRL", "datasets": "Datasets"}

    def extras(self):
        with open(os.path.join(ROOT, "pyproject.toml"), "rb") as handle:
            extras = tomllib.load(handle)["project"]["optional-dependencies"]
        return [re.fullmatch(r"([a-z-]+)>=([0-9.]+),<([0-9.]+)", r) or r
                for name in ("mlx", "torch") for r in extras[name]]

    def test_every_engine_library_is_capped_at_its_next_release_series(self):
        for found in self.extras():
            with self.subTest(found if isinstance(found, str) else found.group(1)):
                self.assertIsInstance(found, re.Match, "needs a lower and an upper bound")
                low, high = ([int(n) for n in v.split(".")] for v in found.group(2, 3))
                self.assertLess(low, high)
                self.assertEqual(len(high), 2 if low[0] == 0 else 1, "next minor for 0.x, else major")

    def test_the_readme_names_the_same_ranges(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
            readme = handle.read()
        requirements = " ".join(readme[readme.index("## Requirements"):readme.index("## Install")].split())
        self.assertEqual(set(self.NAMES), {found.group(1) for found in self.extras()})
        for found in self.extras():
            name, low, high = found.groups()
            self.assertIn("%s %s to %s" % (self.NAMES[name], low, high), requirements)


class SdistTest(unittest.TestCase):

    def test_sdist_has_tests_docs_and_spdx_license(self):
        try:
            import setuptools
        except ImportError:
            self.skipTest("setuptools is not installed")
        if int(setuptools.__version__.split(".")[0]) < 77:
            self.skipTest("setuptools is older than 77, which pyproject.toml requires")
        out = tempfile.mkdtemp(prefix="tune-verdict-sdist-")
        self.addCleanup(shutil.rmtree, out, True)
        src = os.path.join(out, "src")
        shutil.copytree(ROOT, src, symlinks=True, ignore=shutil.ignore_patterns(
            ".git", ".venv", "build", "dist", "*.egg-info", "__pycache__"))
        proc = subprocess.run([sys.executable, "-c", BUILD, out], cwd=src,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        name = proc.stdout.decode("ascii").strip().splitlines()[-1]
        with tarfile.open(os.path.join(out, name)) as archive:
            members = set(m.split("/", 1)[1] for m in archive.getnames() if "/" in m)
            info = archive.extractfile(name[:-len(".tar.gz")] + "/PKG-INFO").read()
        for needed in ("LICENSE", "README.md", "CONTRIBUTING.md", "SECURITY.md",
                       "docs/commands.md", "tests/fixtures.py", "tests/data/study/base.json",
                       "tune_verdict/verdict.py"):
            self.assertIn(needed, members)
        self.assertIn(b"License-Expression: Apache-2.0", info)


if __name__ == "__main__":
    unittest.main()
