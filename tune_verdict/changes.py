# SPDX-License-Identifier: Apache-2.0
"""Which changes beat the original: one folder per version, one results file per repeat."""
import json
import math
import os

from . import stats
from .verdict import InputError, item_p, parse_run

CHANGES_FORMAT = "tune-verdict-changes/1"


def _lower_passes(records):
    """Whether a metric's own pass marks say that lower scores are better: True, False, or None
    when they do not tell."""
    marks = [(m["score"], m.get("threshold"), m.get("success")) for m in records]
    if not all(isinstance(s, bool) and isinstance(t, (int, float)) for _, t, s in marks):
        return None
    higher = all(s == (x >= t) for x, t, s in marks)
    lower = all(s == (x <= t) for x, t, s in marks)
    return lower if higher != lower else None


def _deepeval(obj, where, metric, lower):
    """({question: score}, metric name) from a test run file DeepEval saved."""
    cases = obj["testCases"]
    if obj.get("conversationalTestCases"):
        raise InputError("%s: conversational test cases are not read" % where)
    if not isinstance(cases, list) or not cases:
        raise InputError("%s: no test cases" % where)
    try:
        rows = [(c["input"], {m["name"]: m for m in c.get("metricsData") or []}) for c in cases]
    except (TypeError, KeyError, AttributeError):
        raise InputError("%s: not a test run file as DeepEval saves it" % where)
    names = sorted({name for _, metrics in rows for name in metrics})
    if metric is None:
        if len(names) != 1:
            raise InputError("%s: choose one metric with --metric: %s"
                             % (where, ", ".join(names) or "the file has none"))
        metric = names[0]
    elif metric not in names:
        raise InputError("%s: no metric %r; it has: %s" % (where, metric, ", ".join(names)))
    scores, records = {}, []
    for question, metrics in rows:
        if not isinstance(question, str):
            raise InputError("%s: a test case's input is not text" % where)
        if question in scores:
            raise InputError("%s: two test cases have the same input, so their repeats cannot be "
                             "matched: %.60r" % (where, question))
        score = metrics.get(metric, {}).get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) \
                or not math.isfinite(score):
            raise InputError("%s: %s gave no score for %.60r; a run with missing scores is not "
                             "judged" % (where, metric, question))
        scores[question] = score
        records.append(metrics[metric])
    if _lower_passes(records) is (not lower):
        raise InputError("%s: %s passes when its score is %s its threshold; %s --lower-is-better"
                         % (where, metric, "at or above" if lower else "at or below",
                            "leave out" if lower else "give"))
    return scores, metric


def load(folder, read, metric=None, lower=False):
    """One version: every .json file in FOLDER is one repeat. READ gives a file's JSON."""
    try:
        files = sorted(n for n in os.listdir(folder)
                       if n.endswith(".json") and not n.startswith("."))
    except OSError:
        raise InputError("%s: not a folder that can be read" % folder)
    if not files:
        raise InputError("%s: no .json results files" % folder)
    name = os.path.basename(os.path.abspath(folder))
    if not name.isprintable():
        raise InputError("%r: the folder's name must be printable" % folder)
    runs = []
    for path in (os.path.join(folder, n) for n in files):
        obj = read(path)
        if isinstance(obj, dict) and "testCases" in obj:
            scores, metric = _deepeval(obj, path, metric, lower)
        elif metric is not None:
            raise InputError("%s: --metric is for DeepEval's files, and this is not one, or it is "
                             "mixed with them" % path)
        else:
            scores = parse_run(obj, path)["scores"]
        runs.append(scores)
    return {"name": name, "runs": runs, "metric": metric}


def judge(versions, alpha=0.05, lower=False):
    """Judge every version after the first against the first. LOWER: lower scores are better."""
    if len(versions) < 2:
        raise InputError("give the original's folder and at least one change's")
    names = [v["name"] for v in versions]
    for name in names:
        if names.count(name) > 1:
            raise InputError("two folders are both named %r" % name)
    if len({v["metric"] for v in versions}) > 1:
        raise InputError("the folders hold different metrics: %s"
                         % ", ".join(sorted({str(v["metric"]) for v in versions})))
    items = sorted(versions[0]["runs"][0])
    for v in versions:
        for i, scores in enumerate(v["runs"], 1):
            if set(scores) != set(items):
                raise InputError("%s, file %d: other items than the original's first file (%d "
                                 "missing, %d extra); every run needs the same items"
                                 % (v["name"], i, len(set(items) - set(scores)),
                                    len(set(scores) - set(items))))
    if len(items) < 2:
        raise InputError("one item cannot show a difference; give at least two")
    table = [[[s[i] for i in items] for s in v["runs"]] for v in versions]
    mean = lambda runs: [sum(column) / len(runs) for column in zip(*runs)]

    def row(v, runs):
        scores = [sum(r) / len(r) for r in runs]
        return {"name": v["name"], "repeats": len(runs), "score": sum(scores) / len(scores),
                "spread": [min(scores), max(scores)]}

    original, first = row(versions[0], table[0]), mean(table[0])
    rows = []
    for v, runs in zip(versions[1:], table[1:]):
        r = row(v, runs)
        p, shift = item_p(mean(runs), first), None
        if min(len(runs), len(table[0])) > 1:
            both, shift = stats.repeated(table[0], runs)
            p = max(p, both)
        rows.append({**r, "difference": r["score"] - original["score"], "p": p, "shift": shift})
    for r, clear in zip(rows, stats.holm([r["p"] for r in rows], alpha)):
        r["result"] = ("can't tell" if not clear else
                       "better" if (r["difference"] < 0) == lower else "worse")
    fewest = min([original["repeats"]] + [r["repeats"] for r in rows])
    notes = []
    if len(rows) > 1:
        notes.append("Corrected for %d comparisons with the original: the chance of any false "
                     "claim is kept at %g." % (len(rows), alpha))
    if fewest == 1:
        notes.append("With one repeat of a version, a run that scores high or low as a whole "
                     "looks like a real difference. Give at least 3 repeats of each.")
    elif fewest == 2:
        notes.append("Two repeats show a shift of a whole run only roughly. Give at least 3 of "
                     "each version.")
    if fewest > 1 and max([original["repeats"]] + [r["repeats"] for r in rows]) > 2 * fewest:
        notes.append("The versions have very different numbers of repeats, which can make false "
                     "claims a little more common than %g when whole runs shift. Give every "
                     "version the same number of repeats." % alpha)
    if any(r["result"] == "can't tell" for r in rows):
        notes.append("\"can't tell\" does not mean the versions are equally good; more items or "
                     "repeats may separate them.")
    return {"format": CHANGES_FORMAT, "items": len(items), "metric": versions[0]["metric"],
            "alpha": alpha, "lower_is_better": lower, "original": original, "changes": rows,
            "better": [r["name"] for r in rows if r["result"] == "better"], "notes": notes}


def render(result):
    """The result as text."""
    first = result["original"]
    head = ["version", "repeats", "score", "spread", "difference", "p", "result"]
    rows = [[r["name"], str(r["repeats"]), "%.3f" % r["score"], "%.3f-%.3f" % tuple(r["spread"]),
             "%+.3f" % r["difference"] if r is not first else "-",
             ("<0.0001" if r["p"] < 0.0001 else "%.4f" % r["p"]) if r is not first else "-",
             r["result"] if r is not first else "original"] for r in [first] + result["changes"]]
    widths = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
    lines = ["%d items%s, alpha %g" % (result["items"], ", metric %s" % result["metric"]
                                       if result["metric"] else "", result["alpha"])
             + (", lower is better" if result["lower_is_better"] else ""), ""]
    lines += ["  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in [head] + rows]
    lines += ["", "Better than %s: %s." % (first["name"], ", ".join(result["better"]))
              if result["better"] else "No change is better than %s beyond the noise."
              % first["name"]]
    return "\n".join(lines + result["notes"]) + "\n"
