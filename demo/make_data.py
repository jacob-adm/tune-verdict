# SPDX-License-Identifier: Apache-2.0
"""Writes the demo task: dates written five ways, to be rewritten as YYYY-MM-DD.

800 training and 100 validation examples in mlx-lm's chat format, and 200 eval items, each date
used once across the three. Seeded: the same files every time.

Usage: python3 demo/make_data.py OUT_DIR"""
import calendar
import json
import random
import sys
from pathlib import Path

PROMPT = "Write this date as YYYY-MM-DD. Reply with the date only.\nDate: {}"
SIZES = (("train", 800), ("valid", 100), ("eval", 200))


def ordinal(day):
    if 11 <= day % 100 <= 13:
        return "%dth" % day
    return "%d%s" % (day, {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th"))


FORMATS = [
    lambda y, m, d: "%s %d, %d" % (calendar.month_name[m], d, y),
    lambda y, m, d: "%d %s %d" % (d, calendar.month_name[m], y),
    lambda y, m, d: "the %s of %s, %d" % (ordinal(d), calendar.month_name[m], y),
    lambda y, m, d: "%s %d %d" % (calendar.month_abbr[m], d, y),
    lambda y, m, d: "%d, %s %s" % (y, calendar.month_name[m], ordinal(d)),
]


def splits(seed=18):
    """{split: [(prompt, answer), ...]} with every date in one split only."""
    rng = random.Random(seed)
    dates = set()
    while len(dates) < sum(n for _, n in SIZES):
        year, month = rng.randint(1950, 2049), rng.randint(1, 12)
        dates.add((year, month, rng.randint(1, calendar.monthrange(year, month)[1])))
    dates = sorted(dates)
    rng.shuffle(dates)
    result, start = {}, 0
    for name, count in SIZES:
        result[name] = [(PROMPT.format(rng.choice(FORMATS)(y, m, d)), "%04d-%02d-%02d" % (y, m, d))
                        for y, m, d in dates[start:start + count]]
        start += count
    return result


def write(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits().items():
        with open(out / ("%s.jsonl" % name), "w", encoding="utf-8") as handle:
            for number, (prompt, answer) in enumerate(rows, 1):
                user = {"role": "user", "content": prompt}
                if name == "eval":
                    row = {"id": "date-%03d" % number, "messages": [user], "answer": answer}
                else:
                    row = {"messages": [user, {"role": "assistant", "content": answer}]}
                handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__.split("\n\n")[-1])
    write(sys.argv[1])
