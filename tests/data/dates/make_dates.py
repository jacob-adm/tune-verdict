# SPDX-License-Identifier: Apache-2.0
"""Writes the small date task the engine tests train and score on. Seeded: the same files every time.

Usage: python3 make_dates.py OUT_DIR"""
import calendar
import json
import random
import sys
from pathlib import Path

PROMPT = "Write this date as YYYY-MM-DD. Reply with the date only.\nDate: {}"
FORMATS = [
    lambda y, m, d: "%s %d, %d" % (calendar.month_name[m], d, y),
    lambda y, m, d: "%d %s %d" % (d, calendar.month_name[m], y),
    lambda y, m, d: "%s %d %d" % (calendar.month_abbr[m], d, y),
]


def main(out):
    rng = random.Random(18)
    dates = set()
    while len(dates) < 104:
        y, m = rng.randint(1950, 2049), rng.randint(1, 12)
        dates.add((y, m, rng.randint(1, calendar.monthrange(y, m)[1])))
    dates = sorted(dates)
    rng.shuffle(dates)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", dates[:64]), ("valid", dates[64:80]), ("eval", dates[80:])):
        with open(out / ("%s.jsonl" % name), "w", encoding="utf-8") as handle:
            for i, (y, m, d) in enumerate(rows):
                user = {"role": "user", "content": PROMPT.format(rng.choice(FORMATS)(y, m, d))}
                answer = "%04d-%02d-%02d" % (y, m, d)
                if name == "eval":
                    row = {"id": "date-%02d" % (i + 1), "messages": [user], "answer": answer}
                else:
                    row = {"messages": [user, {"role": "assistant", "content": answer}]}
                handle.write(json.dumps(row) + "\n")


main(Path(sys.argv[1]))
