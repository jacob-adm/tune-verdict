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
import zipfile

try:
    from fixtures import ROOT
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT

BUILD = ("import sys\nfrom setuptools import build_meta\n"
         "print(getattr(build_meta, sys.argv[2])(sys.argv[1]))\n")


def build(test, hook):
    """Build with setuptools' own backend in a copy of the tree; returns (path, stderr)."""
    try:
        import setuptools
    except ImportError:
        test.skipTest("setuptools is not installed")
    if int(setuptools.__version__.split(".")[0]) < 77:
        test.skipTest("setuptools is older than 77, which pyproject.toml requires")
    out = tempfile.mkdtemp(prefix="tune-verdict-build-")
    test.addCleanup(shutil.rmtree, out, True)
    src = os.path.join(out, "src")
    shutil.copytree(ROOT, src, symlinks=True, ignore=shutil.ignore_patterns(
        ".git", ".venv", "build", "dist", "*.egg-info", "__pycache__"))
    proc = subprocess.run([sys.executable, "-c", BUILD, out, hook], cwd=src,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    test.assertEqual(proc.returncode, 0, proc.stderr)
    name = proc.stdout.decode("ascii").strip().splitlines()[-1]
    return os.path.join(out, name), proc.stderr.decode("utf-8", "replace")


class SystemsTest(unittest.TestCase):

    def test_ci_runs_exactly_the_systems_the_package_names(self):
        with open(os.path.join(ROOT, "pyproject.toml"), "rb") as handle:
            classifiers = tomllib.load(handle)["project"]["classifiers"]
        self.assertEqual(sorted(c for c in classifiers if c.startswith("Operating System ::")),
                         ["Operating System :: MacOS", "Operating System :: Microsoft :: Windows",
                          "Operating System :: POSIX :: Linux"])
        with open(os.path.join(ROOT, ".github", "workflows", "test.yml"),
                  encoding="utf-8") as handle:
            matrix = re.search(r"^\s*os: \[(.*)\]$", handle.read(), re.M).group(1)
        self.assertEqual(sorted({s.strip().split("-")[0] for s in matrix.split(",")}),
                         ["macos", "ubuntu", "windows"])


class WorkflowsTest(unittest.TestCase):
    """The release and suite-gate workflows are the ones the other public tools use."""

    def read(self, *parts):
        with open(os.path.join(ROOT, ".github", *parts), encoding="utf-8") as handle:
            return handle.read()

    def test_a_real_model_trains_on_every_change_and_every_week(self):
        test = self.read("workflows", "test.yml")
        live = test[test.index("  live-torch:"):]
        self.assertRegex(test, r'schedule:\n    - cron: "[0-9]+ [0-9]+ \* \* [0-6]"\n')
        self.assertRegex(live, r"MODEL_REVISION: [0-9a-f]{40}\n")
        self.assertIn('sha256sum -c -', live)
        self.assertIn("for f in README.md config.json", live)  # the model card has the licence
        self.assertIn("hashFiles('.github/workflows/test.yml')", live)
        self.assertIn("download.pytorch.org/whl/cpu", live)
        self.assertIn('".[torch]" tensorboard setuptools', live)
        self.assertIn("TUNE_VERDICT_TORCH_MODEL: ${{ runner.temp }}/models/SmolLM2-135M-Instruct", live)
        self.assertIn('TUNE_VERDICT_HUB_LIVE: "1"', live)
        self.assertIn("shell: bash", live[live.index("Tests, with no"):])
        self.assertIn("! grep -E \"skipped '(needs[^']*(TORCH|PyTorch|torch|an engine|tensorboard|HUB_LIVE)|setuptools)\" test.log",
                      live)
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
            readme = " ".join(handle.read().split())
        self.assertIn("CI trains a real model with PyTorch on Linux and Windows on the CPU on every "
                      "change and once a week. CUDA and the Apple GPU have not been tested.", readme)

    def test_a_tag_builds_and_checks_and_publishes_only_when_enabled(self):
        release = self.read("workflows", "release.yml")
        self.assertIn('tags: ["v*"]', release)
        self.assertIn('test "v$version" = "$GITHUB_REF_NAME"', release)
        self.assertIn("twine check --strict", release)
        self.assertIn("if: vars.PUBLISH_TO_PYPI == 'true'", release)
        self.assertIn("environment: pypi", release)

    def test_pull_requests_run_the_pinned_suite_gate(self):
        gate = self.read("workflows", "suite-gate.yml")
        self.assertRegex(gate, r"uses: jacob-adm/suite-gate@[0-9a-f]{40} # v0\.15\.1\n")
        self.assertIn("rules: .github/suite-gate-rules.json", gate)
        self.assertEqual(json.loads(self.read("suite-gate-rules.json"))["format"], "gate-rules/1")

    def test_the_statistics_are_checked_against_scipy_with_nothing_skipped(self):
        test = self.read("workflows", "test.yml")
        step = test[test.index("- name: Statistics agree with SciPy"):]
        self.assertIn("if: matrix.os == 'ubuntu-22.04'", step)
        self.assertIn("shell: bash", step)
        self.assertIn("python -m pip install scipy\n", step)
        self.assertIn("python -m unittest tests.test_stats -v 2>&1 | tee stats.log\n", step)
        self.assertIn('! grep -q "skipped" stats.log\n', step)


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
        path, _ = build(self, "build_sdist")
        name = os.path.basename(path)
        with tarfile.open(path) as archive:
            members = set(m.split("/", 1)[1] for m in archive.getnames() if "/" in m)
            info = archive.extractfile(name[:-len(".tar.gz")] + "/PKG-INFO").read()
        for needed in ("LICENSE", "README.md", "CONTRIBUTING.md", "SECURITY.md",
                       "docs/commands.md", "tests/fixtures.py", "tests/data/study/base.json",
                       "tune_verdict/verdict.py", "tune_verdict/web/index.html"):
            self.assertIn(needed, members)
        self.assertIn(b"License-Expression: Apache-2.0", info)


class WheelTest(unittest.TestCase):

    def test_the_wheel_carries_the_board_and_builds_without_warnings_about_it(self):
        path, stderr = build(self, "build_wheel")
        with zipfile.ZipFile(path) as wheel:
            names = set(wheel.namelist())
        for page in ("index.html", "app.js", "style.css"):
            self.assertIn("tune_verdict/web/" + page, names)
        self.assertNotIn("absent from the `packages` configuration", stderr)


if __name__ == "__main__":
    unittest.main()
