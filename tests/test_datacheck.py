# SPDX-License-Identifier: Apache-2.0
"""The data check: examples counted against --max-seq-length as mlx-lm builds them, the copy
without examples that keep no answer token, and the data refused before any work."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from tune_verdict import datacheck


class Words:
    """A stand-in tokenizer: each message is a start token, one token per word and an end token;
    the generation prompt is one start token."""
    eos_token_id = 0

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False,
                            return_dict=True):
        assert return_dict is False
        ids = []
        for message in messages:
            ids += [1] + [2] * len(message["content"].split()) + [3]
        return ids + ([1] if add_generation_prompt else [])

    def encode(self, text):
        return [2] * len(text.split())


def chat(prompt_words, answer_words):
    return {"messages": [{"role": "user", "content": " ".join(["w"] * prompt_words)},
                         {"role": "assistant", "content": " ".join(["a"] * answer_words)}]}


class Folder(unittest.TestCase):

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="tune-verdict-data-"))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def data(self, train, valid):
        folder = self.dir / "data"
        folder.mkdir(exist_ok=True)
        for part, rows in (("train", train), ("valid", valid)):
            (folder / ("%s.jsonl" % part)).write_text("".join(json.dumps(r) + "\n" for r in rows))
        return folder


class CountTest(Folder):

    def test_chat_rows_are_counted_as_mlx_lm_builds_them(self):
        # 3-word prompt, 1-word answer: 5 + 3 = 8 tokens, the answer starts at 5 + 1 = 6
        self.assertEqual(datacheck.lengths(Words(), chat(3, 1), "chat"), (8, 6))
        row = {"prompt": "w w", "completion": "a"}
        self.assertEqual(datacheck.lengths(Words(), row, "completion"), (7, 5))
        self.assertEqual(datacheck.lengths(Words(), {"text": "t t t"}, "text"), (4, 0))

    def test_cut_answers_partly_and_fully_and_the_longest(self):
        data = self.data([chat(3, 1), chat(5, 3), chat(10, 1), chat(2, 1)],
                         [chat(3, 1), chat(12, 2)])
        measured = datacheck.measure(Words(), data)
        result = datacheck.summary(measured, 10, mask_prompt=True)
        self.assertEqual(result["train"], {"examples": 4, "cut": 2, "answer_partly_cut": 1,
                                           "answer_cut": 1, "dropped": 1, "longest": 15})
        self.assertEqual(result["valid"]["dropped"], 1)
        self.assertEqual((result["format"], result["max_seq_length"]), ("chat", 10))
        self.assertEqual(datacheck.describe(datacheck.public(result)),
                         "At --max-seq-length 10: 2 of 4 train examples cut (longest 15 tokens), "
                         "1 left out with no answer token left; 1 of 2 valid examples cut "
                         "(longest 18 tokens), 1 left out with no answer token left.")
        self.assertNotIn("_keep", datacheck.public(result))

    def test_an_answer_starting_at_the_limit_keeps_no_token(self):
        # a 7-word prompt's answer starts at 10: at --max-seq-length 10 nothing of it is left
        measured = datacheck.measure(Words(), self.data([chat(7, 1), chat(6, 1)], [chat(2, 1)]))
        counts = datacheck.summary(measured, 10, mask_prompt=True)["train"]
        self.assertEqual((counts["answer_cut"], counts["answer_partly_cut"], counts["dropped"]),
                         (1, 1, 1))

    def test_nothing_cut_says_nothing(self):
        measured = datacheck.measure(Words(), self.data([chat(3, 1)], [chat(2, 1)]))
        self.assertIsNone(datacheck.describe(datacheck.summary(measured, 2048, True)))

    def test_the_format_comes_from_the_first_row(self):
        data = self.data([{"text": "a b"}, {"text": "c"}], [{"text": "d"}])
        result = datacheck.summary(datacheck.measure(Words(), data), 2, mask_prompt=True)
        self.assertEqual((result["format"], result["train"]["cut"], result["train"]["dropped"]),
                         ("text", 1, 0))
        bad = self.data([{"messages": []}, {"text": "x"}], [{"text": "y"}])
        with self.assertRaisesRegex(datacheck.DataError, "line 2: cannot be tokenized as a chat"):
            datacheck.measure(Words(), bad)


class SameExamplesTest(Folder):

    def test_with_mask_prompt_the_copy_leaves_out_answerless_examples(self):
        train = [chat(3, 1), chat(10, 1), chat(2, 1)]
        data = self.data(train, [chat(3, 1)])
        measured = datacheck.measure(Words(), data)
        result = datacheck.summary(measured, 10, mask_prompt=True)
        used = datacheck.write(measured, result, data, self.dir / "run")
        self.assertEqual(used, (self.dir / "run" / "data").resolve())
        kept = [json.loads(l) for l in (used / "train.jsonl").read_text().splitlines()]
        self.assertEqual(kept, [train[0], train[2]])
        self.assertEqual((used / "valid.jsonl").read_text(), json.dumps(chat(3, 1)) + "\n")

    def test_without_mask_prompt_or_drops_the_data_is_used_as_it_is(self):
        data = self.data([chat(3, 1), chat(10, 1)], [chat(3, 1)])
        measured = datacheck.measure(Words(), data)
        result = datacheck.summary(measured, 10, mask_prompt=False)
        self.assertEqual((result["train"]["answer_cut"], result["train"]["dropped"]), (1, 0))
        self.assertEqual(datacheck.write(measured, result, data, self.dir / "run"),
                         data.resolve())
        self.assertFalse((self.dir / "run").exists())


class RefusedTest(Folder):

    def test_a_split_with_nothing_left_is_refused(self):
        for train, valid, part, shortest in (([chat(10, 1), chat(12, 1)], [chat(2, 1)], "train",
                                              13),
                                             ([chat(2, 1)], [chat(20, 1)], "valid", 23)):
            with self.subTest(part):
                measured = datacheck.measure(Words(), self.data(train, valid))
                with self.assertRaisesRegex(
                        datacheck.DataError, "every %s example would keep no answer token at "
                        "--max-seq-length 10: the shortest prompt is %d tokens" % (part, shortest)):
                    datacheck.summary(measured, 10, mask_prompt=True)
                datacheck.summary(measured, 10, mask_prompt=False)  # trains on the prompts

    def test_an_empty_split_is_refused(self):
        with self.assertRaisesRegex(datacheck.DataError, "valid.jsonl: no examples"):
            datacheck.measure(Words(), self.data([chat(2, 1)], []))


if __name__ == "__main__":
    unittest.main()
