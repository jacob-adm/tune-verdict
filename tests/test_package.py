# SPDX-License-Identifier: Apache-2.0
"""The source distribution carries everything its tests need."""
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
