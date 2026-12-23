# SPDX-License-Identifier: Apache-2.0
"""Training examples against --max-seq-length, before any training.

Each train and valid example is counted with the model's own tokenizer and chat template the
way mlx-lm builds it: the row format comes from the first row; a chat row is the template of all
its messages, its answer starting after the template of all but the last; a prompt and
completion row is a user turn and an assistant turn; a text row is its tokens and an end token.
Both engines keep the start of a longer example. With --mask-prompt only the answer trains, so
an example whose answer starts at or past the limit trains on nothing: mlx-lm keeps it, TRL
drops it. tune-verdict leaves such examples out of a copy of the data, so both engines train on
the same examples."""
import json
import os
from pathlib import Path

PARTS = ("train", "valid")


class DataError(ValueError):
    """Training data the run cannot use, with the reason."""


def load_tokenizer(model):
    """The model's tokenizer, through transformers (installed with either engine)."""
    before = os.environ.get("TRANSFORMERS_VERBOSITY")
    os.environ["TRANSFORMERS_VERBOSITY"] = "error"  # no import notices on the user's terminal
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(model)
    finally:
        if before is None:
            os.environ.pop("TRANSFORMERS_VERBOSITY", None)
        else:
            os.environ["TRANSFORMERS_VERBOSITY"] = before


def _rows(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _kind(row, where):
    if isinstance(row, dict) and "prompt" in row and "completion" in row:
        return "completion"
    if isinstance(row, dict) and "messages" in row:
        return "chat"
    if isinstance(row, dict) and "text" in row:
        return "text"
    raise DataError("%s: a row needs messages, prompt and completion, or text" % where)


def _ids(tokenizer, messages, tools, generation):
    return tokenizer.apply_chat_template(messages, tools=tools,
                                         add_generation_prompt=generation, return_dict=False)


def lengths(tokenizer, row, kind):
    """(tokens, where the answer starts) for one row, as mlx-lm builds it."""
    tools = row.get("tools")
    if kind == "completion":
        messages = [{"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": row["completion"]}]
        return (len(_ids(tokenizer, messages, tools, False)),
                len(_ids(tokenizer, messages[:1], tools, True)))
    if kind == "chat":
        messages = row["messages"]
        last_is_answer = bool(messages) and messages[-1].get("role") == "assistant"
        return (len(_ids(tokenizer, messages, tools, False)),
                len(_ids(tokenizer, messages[:-1], tools, last_is_answer)))
    tokens = tokenizer.encode(row["text"])
    return len(tokens) + (0 if tokens and tokens[-1] == tokenizer.eos_token_id else 1), 0


def measure(tokenizer, data):
    """Per split of the data folder: the rows and (tokens, answer start) for each."""
    measured = {}
    kind = None
    for part in PARTS:
        path = Path(data) / ("%s.jsonl" % part)
        rows = _rows(path)
        if not rows:
            raise DataError("%s: no examples" % path)
        kind = kind or _kind(rows[0], "%s line 1" % path)
        sizes = []
        for number, row in enumerate(rows, 1):
            try:
                sizes.append(lengths(tokenizer, row, kind))
            except (KeyError, TypeError, ValueError) as exc:
                raise DataError("%s line %d: cannot be tokenized as a %s row (%s)"
                                % (path, number, kind, exc))
        measured[part] = {"rows": rows, "sizes": sizes}
    measured["kind"] = kind
    return measured


def summary(measured, max_seq_length, mask_prompt):
    """What --max-seq-length does to each split; the rows kept are in "_keep"."""
    result = {"max_seq_length": max_seq_length, "mask_prompt": bool(mask_prompt),
              "format": measured["kind"], "_keep": {}}
    for part in PARTS:
        sizes = measured[part]["sizes"]
        no_answer = [start >= max_seq_length for _, start in sizes]
        drop = no_answer if mask_prompt and measured["kind"] != "text" else [False] * len(sizes)
        result[part] = {
            "examples": len(sizes),
            "cut": sum(total > max_seq_length for total, _ in sizes),
            "answer_partly_cut": sum(start < max_seq_length < total for total, start in sizes),
            "answer_cut": sum(no_answer) if measured["kind"] != "text" else 0,
            "dropped": sum(drop),
            "longest": max(total for total, _ in sizes)}
        if all(drop):
            shortest = min(start for _, start in sizes)
            raise DataError("every %s example would keep no answer token at --max-seq-length %d: "
                            "the shortest prompt is %d tokens" % (part, max_seq_length, shortest))
        result["_keep"][part] = [not d for d in drop]
    return result


def public(result):
    """The summary as run.json records it."""
    return {k: v for k, v in result.items() if not k.startswith("_")}


def write(measured, result, data, out):
    """The data folder the engine trains on: DATA itself, or OUT/data without the dropped
    examples."""
    if not any(result[part]["dropped"] for part in PARTS):
        return Path(data).resolve()
    folder = Path(out) / "data"
    folder.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        with open(folder / ("%s.jsonl" % part), "w", encoding="utf-8") as handle:
            for row, keep in zip(measured[part]["rows"], result["_keep"][part]):
                if keep:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return folder.resolve()


def describe(result):
    """One line for the user, or None when nothing is cut."""
    if not any(result[part]["cut"] for part in PARTS):
        return None
    parts = []
    for part in PARTS:
        counts = result[part]
        if counts["cut"]:
            text = "%d of %d %s examples cut (longest %d tokens)" % (
                counts["cut"], counts["examples"], part, counts["longest"])
            if counts["dropped"]:
                text += ", %d left out with no answer token left" % counts["dropped"]
            elif counts["answer_cut"]:
                text += ", %d with no answer token left" % counts["answer_cut"]
            parts.append(text)
    return "At --max-seq-length %d: %s." % (result["max_seq_length"], "; ".join(parts))
