# SPDX-License-Identifier: Apache-2.0
"""The verdict: which runs score better than which, beyond the noise in the eval set, and,
when runs differ only by seed, which settings do over their seeds."""
import json
import math

from . import stats

RUN_FORMAT = "tune-verdict-run/1"
VERDICT_FORMAT = "tune-verdict-verdict/1"
MAX_ITEMS = 1000000
MAX_NAME = 200


class InputError(ValueError):
    """Input that cannot be judged, with the reason."""


def _number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def parse_run(obj, where):
    """Check one tune-verdict-run/1 object and return the parts the verdict uses."""
    if not isinstance(obj, dict) or obj.get("format") != RUN_FORMAT:
        raise InputError("%s: not a %s object" % (where, RUN_FORMAT))
    name = obj.get("run")
    if not isinstance(name, str) or not 0 < len(name) <= MAX_NAME or not name.isprintable():
        raise InputError("%s: \"run\" must be a printable name of 1 to %d characters"
                         % (where, MAX_NAME))
    scores = obj.get("scores")
    if not isinstance(scores, dict) or not scores:
        raise InputError("%s: \"scores\" must map item ids to numbers" % where)
    if len(scores) > MAX_ITEMS:
        raise InputError("%s: more than %d items" % (where, MAX_ITEMS))
    for value in scores.values():
        if not _number(value):
            raise InputError("%s: every score must be a finite number" % where)
    cost = obj.get("cost")
    if cost is not None and not (_number(cost) and cost >= 0):
        raise InputError("%s: \"cost\" must be a number of 0 or more" % where)
    knobs = obj.get("knobs", {})
    if not isinstance(knobs, dict):
        raise InputError("%s: \"knobs\" must be an object" % where)
    return {"run": name, "scores": scores, "cost": cost, "knobs": knobs}


def _compare(a, b, binary, seed):
    if binary:
        p, only_a, only_b = stats.mcnemar(a, b)
        return {"p": p, "only_first": only_a, "only_second": only_b}
    return {"p": stats.sign_flip(a, b, seed=seed),
            "mean_difference": (sum(a) - sum(b)) / len(a)}


def _value(v):
    return v if isinstance(v, str) else json.dumps(v)


def item_p(a, b, seed=0):
    """The paired test on two versions' item scores: McNemar for pass/fail, else permutation."""
    if all(x in (0, 1) for x in a + b):
        return stats.mcnemar(a, b)[0]
    return stats.grouped_flip([x - y for x, y in zip(a, b)], seed=seed)


def _settings(runs, table, vec, base, alpha, seed, stopped):
    """Runs that share every knob but the seed, judged over their seeds; None when there are no
    seeds to judge over. With pass/fail scores a stopped run counts in its setting as a run that
    got every item wrong; with other scores it is listed and not counted. A stopped run without
    a seed cannot be placed and is left out."""
    if not all("seed" in r["knobs"] for r in runs):
        return None
    halted = [h for h in stopped if "seed" in h["knobs"]]
    groups = {}
    for entry, was_stopped in [(r, False) for r in runs] + [(h, True) for h in halted]:
        key = json.dumps({k: v for k, v in entry["knobs"].items() if k != "seed"}, sort_keys=True)
        groups.setdefault(key, []).append((entry, was_stopped))
    if max(len(g) for g in groups.values()) < 2:
        return None
    score = {t["run"]: t["score"] for t in table}
    n = len(vec[runs[0]["run"]])
    counted = all(x in (0, 1) for v in vec.values() for x in v)
    if not counted:  # a setting whose every run stopped has nothing to judge
        groups = {k: g for k, g in groups.items() if any(not w for _, w in g)}
    knobs = [json.loads(k) for k in groups]
    differ = [k for k in sorted({k for ks in knobs for k in ks})
              if len({json.dumps(ks.get(k)) for ks in knobs}) > 1]
    rows = []
    for ks, members in zip(knobs, groups.values()):
        done = sorted((e for e, w in members if not w), key=lambda r: r["run"])
        lost = sorted((e for e, w in members if w), key=lambda r: r["run"])
        names = [r["run"] for r in done]
        vectors = [vec[m] for m in names] + ([[0] * n] * len(lost) if counted else [])
        scores = [score[m] for m in names] + ([0.0] * len(lost) if counted else [])
        costs = [r["cost"] for r in done]
        rows.append({"setting": " ".join("%s=%s" % (k, _value(ks.get(k))) for k in differ)
                     or "every run",
                     "knobs": {k: ks.get(k) for k in differ}, "runs": names,
                     "seeds": [r["knobs"]["seed"] for r in done],
                     "stopped": [{"run": h["run"], "seed": h["knobs"]["seed"]} for h in lost],
                     "score": sum(scores) / len(scores), "spread": [min(scores), max(scores)],
                     "cost": None if not costs or None in costs else sum(costs) / len(costs),
                     "_scores": scores,
                     "_mean": [sum(v[i] for v in vectors) / len(vectors) for i in range(n)]})
    rows.sort(key=lambda t: t["setting"])
    cheap = lambda t: math.inf if t["cost"] is None else t["cost"]
    best = min(rows, key=lambda t: (-t["score"], cheap(t), t["setting"]))
    others = [t for t in rows if t is not best]
    for t in others:
        seeds_p = stats.split_test(best["_scores"], t["_scores"], seed=seed)
        items_p = item_p(best["_mean"], t["_mean"], seed)
        t["vs_best"] = {"p": max(seeds_p, items_p), "p_seeds": seeds_p, "p_items": items_p}
    for t, worse in zip(others, stats.holm([t["vs_best"]["p"] for t in others], alpha)):
        t["status"] = "worse" if worse else "tied"
    best["status"] = "best"
    tied = [best] + [t for t in others if t["status"] == "tied"]
    winner = best if len(tied) == 1 else None
    if not others:
        reason = "Every run has the same setting."
    elif winner:
        reason = ("%s scores better than every other setting beyond the seed noise and the item "
                  "noise." % best["setting"])
    else:
        reason = ("No single best setting: %d settings are tied with the best within the noise."
                  % len(tied))
    if base:
        base_score = sum(vec[base["run"]]) / n
        for t in rows:
            seeds_p = stats.sign_test([x - base_score for x in t["_scores"]])
            items_p = item_p(t["_mean"], vec[base["run"]], seed)
            t["vs_base"] = {"p": max(seeds_p, items_p), "p_seeds": seeds_p, "p_items": items_p}
        for t, sig in zip(rows, stats.holm([t["vs_base"]["p"] for t in rows], alpha)):
            t["vs_base"]["result"] = ("same" if not sig else
                                      "better" if t["score"] > base_score else "worse")
        reason += {"better": " %s beats the base over its seeds beyond the noise.",
                   "same": " %s does not beat the base over its seeds beyond the noise.",
                   "worse": " %s is worse than the base over its seeds."}[
                       best["vs_base"]["result"]] % (best["setting"] if others else "It")
    # Holm's first step needs the smallest p at or below alpha / m, so with fewer seeds than
    # an exact test needs for that, no setting claim of the kind can be made in this verdict.
    most = max(len(t["_scores"]) for t in rows)
    apart, over_base = stats.fewest_seeds(alpha), stats.fewest_one_way(alpha)
    if others and most < stats.fewest_seeds(alpha / len(others)):
        reason += (" With at most %d seeds in a setting, no two settings can be told apart beyond "
                   "the seed noise: that takes %d seeds in each%s."
                   % (most, stats.fewest_seeds(alpha / len(others)), "" if len(others) == 1 else
                      ", with Holm's correction across the %d comparisons with the best"
                      % len(others)))
    if base and most < stats.fewest_one_way(alpha / len(rows)):
        reason += (" No setting can beat the base over its seeds with fewer than %d seeds%s."
                   % (stats.fewest_one_way(alpha / len(rows)), "" if len(rows) == 1 else
                      ", with Holm's correction across the %d settings" % len(rows)))
    for t in rows:
        del t["_scores"], t["_mean"]
    notes = []
    if halted:
        notes.append("%d runs the blow-up alarm stopped %s." % (len(halted), (
            "count in their settings as runs that got every item wrong: they left no model to use"
            if counted else "are not counted: with scores other than pass/fail there is no score "
            "for a run that left no model")))
    return {"knobs": differ, "rows": rows, "best": best["setting"],
            "tied": [t["setting"] for t in tied], "winner": winner["setting"] if winner else None,
            "supported": winner is not None and (not base or
                                                 best["vs_base"]["result"] == "better"),
            "reason": reason,
            "notes": notes + ["Two settings can be told apart beyond the seed noise only with at least %d "
                      "seeds in each, and a setting can beat the base only with at least %d, at "
                      "alpha %g before the correction for several comparisons."
                      % (apart, over_base, alpha)]}


def decide(runs, base=None, alpha=0.05, seed=0, stopped=()):
    """Judge parsed runs against each other and, if given, against the base run. STOPPED, runs
    the blow-up alarm stopped ({"run", "knobs"} each), count only in the settings."""
    if len(runs) + (base is not None) < 2:
        raise InputError("give two runs, or one run and --base")
    names = [r["run"] for r in runs] + ([base["run"]] if base else [])
    for name in names:
        if names.count(name) > 1:
            raise InputError("two runs are both named %r" % name)
    items = sorted(runs[0]["scores"])
    keys = set(items)
    for r in runs[1:] + ([base] if base else []):
        if set(r["scores"]) != keys:
            raise InputError("%r and %r score different items (%d missing, %d extra); runs are "
                             "compared item by item, so every run needs the same items"
                             % (r["run"], runs[0]["run"], len(keys - set(r["scores"])),
                                len(set(r["scores"]) - keys)))
    every = runs + ([base] if base else [])
    binary = all(v in (0, 1) for r in every for v in r["scores"].values())
    vec = {r["run"]: [r["scores"][i] for i in items] for r in every}
    n = len(items)

    def row(r):
        v = vec[r["run"]]
        low, high = stats.wilson(sum(v), n) if binary else stats.mean_interval(v)
        return {"run": r["run"], "score": sum(v) / n, "interval": [low, high],
                "cost": r["cost"], "knobs": r["knobs"]}

    table = [row(r) for r in runs]
    cheap = lambda t: math.inf if t["cost"] is None else t["cost"]
    best = min(table, key=lambda t: (-t["score"], cheap(t), t["run"]))
    others = [t for t in table if t is not best]
    for t in others:
        t["vs_best"] = _compare(vec[best["run"]], vec[t["run"]], binary, seed)
    for t, worse in zip(others, stats.holm([t["vs_best"]["p"] for t in others], alpha)):
        t["status"] = "worse" if worse else "tied"
    best["status"] = "best"
    tied = [best] + [t for t in others if t["status"] == "tied"]

    if base:
        base_row = row(base)
        for t in table:
            t["vs_base"] = _compare(vec[t["run"]], vec[base["run"]], binary, seed)
        for t, sig in zip(table, stats.holm([t["vs_base"]["p"] for t in table], alpha)):
            t["vs_base"]["result"] = ("same" if not sig else
                                      "better" if t["score"] > base_row["score"] else "worse")

    winner = best if len(tied) == 1 else None
    if winner:
        pick = winner
        reason = ("%s scores better than every other run beyond the noise." % best["run"]
                  if others else "%s is the only run." % best["run"])
    elif all(t["cost"] is not None for t in tied):
        pick = min(tied, key=lambda t: (t["cost"], -t["score"], t["run"]))
        reason = ("No single winner: %d runs are tied with the best within the noise. "
                  "%s is the cheapest of them." % (len(tied), pick["run"]))
    else:
        pick = best
        reason = ("No single winner: %d runs are tied with the best within the noise. "
                  "%s has the highest score; give every run a cost to pick the cheapest."
                  % (len(tied), pick["run"]))
    supported = winner is not None
    recommended = pick["run"]
    if base:
        result = pick["vs_base"]["result"]
        reason += {"better": " It beats the base beyond the noise.",
                   "same": " It does not beat the base beyond the noise: keep the base.",
                   "worse": " It is worse than the base: keep the base."}[result]
        supported = supported and result == "better"
        if result != "better":
            recommended = base["run"]

    notes = []
    if binary:
        notes.append("An exact paired test needs at least %d items that one run gets right and "
                     "the other gets wrong, all the same way, before p falls below %g."
                     % (stats.fewest_one_way(alpha), alpha))
        low, high = stats.wilson(n // 2, n)
        notes.append("With %d items a score near 50%% has a 95%% interval about %.0f points wide."
                     % (n, 100 * (high - low)))
    return {"format": VERDICT_FORMAT, "items": n, "scores": "pass/fail" if binary else "continuous",
            "alpha": alpha, "runs": table, "base": base_row if base else None,
            "best": best["run"], "tied": [t["run"] for t in tied],
            "winner": winner["run"] if winner else None, "recommended": recommended,
            "supported": supported, "reason": reason, "notes": notes,
            "settings": _settings(runs, table, vec, base, alpha, seed, stopped)}
