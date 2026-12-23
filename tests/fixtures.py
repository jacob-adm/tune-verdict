# SPDX-License-Identifier: Apache-2.0
"""Paths and helpers the tests share."""
import io
import os

from tune_verdict import cli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY = os.path.join(ROOT, "tests", "data", "study")
BASE = os.path.join(STUDY, "base.json")
RUNS = sorted(os.path.join(STUDY, n) for n in os.listdir(STUDY) if n.startswith("r"))


def call(*argv):
    """Run the command in process: (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(list(argv), stdout=out, stderr=err)
    return code, out.getvalue(), err.getvalue()


def run_obj(name, scores, cost=None):
    obj = {"format": "tune-verdict-run/1", "run": name,
           "scores": {"item-%03d" % i: s for i, s in enumerate(scores)}}
    if cost is not None:
        obj["cost"] = cost
    return obj
