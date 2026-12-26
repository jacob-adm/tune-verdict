# SPDX-License-Identifier: Apache-2.0
"""The private eval set: one JSON object per line, and how an answer is scored."""
import json
import re

MAX_BYTES = 64 * 1024 * 1024
MAX_ITEMS = 100000
MAX_ID = 200
MATCHES = ("exact", "contains", "json")
FENCE = re.compile(r"```[^\n`]*\n(.*?)```", re.S)


class EvalError(ValueError):
    """An eval file that cannot be used, with the reason."""


def _messages(value):
    return (isinstance(value, list) and value and all(
        isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)
        for m in value))


def _call_problem(row):
    """What is wrong with an item's "tools" and "call", or None."""
    tools = row.get("tools")
    if "tools" in row and not (isinstance(tools, list) and tools and all(
            isinstance(t, dict) and isinstance(t.get("function"), dict)
            and isinstance(t["function"].get("name"), str) for t in tools)):
        return "\"tools\" must be a list of {\"type\", \"function\": {\"name\", ...}}"
    if "tools" in row and "messages" not in row:
        return "\"tools\" needs \"messages\""
    if "call" not in row:
        return None
    call = row["call"]
    if "answer" in row:
        return "give exactly one of \"answer\" and \"call\""
    if not (isinstance(call, dict) and isinstance(call.get("name"), str)
            and isinstance(call.get("arguments"), dict)):
        return "\"call\" must be {\"name\", \"arguments\": {...}}"
    if call["name"] not in [t["function"]["name"] for t in tools or []]:
        return "\"call\" names no tool in \"tools\""
    return None


def load(path, tools=False):
    """Read an eval file: {"id", "messages" or "prompt", "answer"} per line. With TOOLS, an item
    may also have "tools", and a "call" in place of "answer"; without, such an item is refused."""
    try:
        with open(path, "rb") as handle:
            data = handle.read(MAX_BYTES + 1)
    except OSError:
        raise EvalError("%s: cannot be read" % path)
    if len(data) > MAX_BYTES:
        raise EvalError("%s: larger than %d MiB" % (path, MAX_BYTES // (1024 * 1024)))
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise EvalError("%s: not UTF-8" % path)
    items, seen = [], set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        where = "%s line %d" % (path, number)
        try:
            row = json.loads(line)
        except ValueError:
            raise EvalError("%s: not JSON" % where)
        if not isinstance(row, dict):
            raise EvalError("%s: not a JSON object" % where)
        item_id = row.get("id")
        if not isinstance(item_id, str) or not 0 < len(item_id) <= MAX_ID or not item_id.isprintable():
            raise EvalError("%s: \"id\" must be a printable string of 1 to %d characters"
                            % (where, MAX_ID))
        if item_id in seen:
            raise EvalError("%s: id %r is used twice" % (where, item_id))
        seen.add(item_id)
        if not tools and ("tools" in row or "call" in row):
            raise EvalError("%s: items with \"tools\" or \"call\" are for tune-verdict template; "
                            "this command cannot give a model tools" % where)
        problem = _call_problem(row)
        if problem:
            raise EvalError("%s: %s" % (where, problem))
        answer = row.get("answer")
        if "call" not in row and not (isinstance(answer, str) and answer.strip()):
            raise EvalError("%s: \"answer\" must be a non-empty string" % where)
        has_prompt, has_messages = "prompt" in row, "messages" in row
        if has_prompt == has_messages:
            raise EvalError("%s: give exactly one of \"prompt\" and \"messages\"" % where)
        if has_prompt and not isinstance(row["prompt"], str):
            raise EvalError("%s: \"prompt\" must be a string" % where)
        if has_messages and not _messages(row["messages"]):
            raise EvalError("%s: \"messages\" must be a list of {\"role\", \"content\"} strings"
                            % where)
        item = {"id": item_id}
        item.update((k, row[k]) for k in ("answer", "tools", "call") if k in row)
        item["messages" if has_messages else "prompt"] = row["messages" if has_messages else "prompt"]
        items.append(item)
        if len(items) > MAX_ITEMS:
            raise EvalError("%s: more than %d items" % (path, MAX_ITEMS))
    if not items:
        raise EvalError("%s: no items" % path)
    return items


def check(items, match, path):
    """Refuse answers the match rule cannot use, before any work: with json, every answer must be
    JSON text."""
    if match != "json":
        return
    for item in items:
        if "call" in item:
            continue
        try:
            json.loads(item["answer"])
        except ValueError:
            raise EvalError("%s: item %s: with --match json the answer must be JSON text, such "
                            "as {\"value\": 42} or \"a string\" in quotes" % (path, item["id"]))


_NOTHING = object()


def read_json(output):
    """The JSON value in a model's output: the first fenced code block if there is one, else the
    whole output, else the first object or array in it. _NOTHING when there is none."""
    fenced = FENCE.search(output)
    text = (fenced.group(1) if fenced else output).strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if starts:
        try:
            return json.JSONDecoder().raw_decode(text, min(starts))[0]
        except ValueError:
            pass
    return _NOTHING


def same(a, b):
    """Equal as JSON values: objects by keys and values in any order, arrays in order, numbers by
    value, and true, false and null equal only to themselves."""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def score_call(calls, expected):
    """1 if CALLS, [{"name", "arguments" as JSON text}], is exactly the EXPECTED call, else 0."""
    if len(calls) != 1 or calls[0].get("name") != expected["name"]:
        return 0
    try:
        arguments = json.loads(calls[0].get("arguments") or "")
    except (TypeError, ValueError):
        return 0
    return int(same(arguments, expected["arguments"]))


def score(output, answer, match):
    """1 if the model's output answers the item, else 0.

    exact: the first non-empty line of the output, trimmed, equals the answer, trimmed.
    contains: the answer, trimmed, appears anywhere in the output.
    json: the JSON value in the output (see read_json) equals the answer's (see same)."""
    if match == "json":
        found = read_json(output)
        return int(found is not _NOTHING and same(found, json.loads(answer)))
    if match == "contains":
        return int(answer.strip() in output)
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return int(bool(lines) and lines[0] == answer.strip())
