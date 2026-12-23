# SPDX-License-Identifier: Apache-2.0
"""The demo task: the same files every time, each date in one split, in the formats that run and
sweep read."""
import importlib.util
import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    from fixtures import ROOT
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT
from tune_verdict import datacheck, evalset


def make_data():
    spec = importlib.util.spec_from_file_location(
        "make_data", os.path.join(ROOT, "demo", "make_data.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DemoDataTest(unittest.TestCase):

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="tune-verdict-demo-"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.module = make_data()

    def test_the_same_files_every_time(self):
        self.module.write(self.dir / "a")
        self.module.write(self.dir / "b")
        for name, count in (("train", 800), ("valid", 100), ("eval", 200)):
            first = (self.dir / "a" / ("%s.jsonl" % name)).read_bytes()
            self.assertEqual(first, (self.dir / "b" / ("%s.jsonl" % name)).read_bytes(), name)
            self.assertEqual(len(first.splitlines()), count, name)

    def test_each_date_is_in_one_split(self):
        splits = self.module.splits()
        answers = {name: {answer for _, answer in rows} for name, rows in splits.items()}
        self.assertEqual(sum(len(a) for a in answers.values()), 1100)
        self.assertFalse(answers["eval"] & (answers["train"] | answers["valid"]))
        for rows in splits.values():
            for _, answer in rows:
                self.assertRegex(answer, r"^\d{4}-\d{2}-\d{2}$")

    def test_the_files_are_what_run_and_sweep_read(self):
        self.module.write(self.dir)
        items = evalset.load(str(self.dir / "eval.jsonl"))
        self.assertEqual(len(items), 200)
        evalset.check(items, "exact", str(self.dir / "eval.jsonl"))
        first = json.loads((self.dir / "train.jsonl").read_text().splitlines()[0])
        self.assertEqual(datacheck._kind(first, "train"), "chat")
        self.assertEqual([m["role"] for m in first["messages"]], ["user", "assistant"])
        self.assertTrue(re.match(r"Write this date as YYYY-MM-DD", first["messages"][0]["content"]))


if __name__ == "__main__":
    unittest.main()
