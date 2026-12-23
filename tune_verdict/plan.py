# SPDX-License-Identifier: Apache-2.0
"""How large a gain an eval set can show, before any training: the exact power of the paired
test the verdict uses (stats.mcnemar) when two runs are compared item by item.

Two runs give the same answer on most items. Of the n items, each one changes (one run right,
the other wrong) with probability `changed`, and a changed item goes to the better run with
probability (changed + gain) / (2 x changed). The verdict names the better run when the
two-sided exact binomial test on the changed items gives p <= alpha and the better run has more
of them. The power sums that over the binomial number of changed items and their split."""
import math
from statistics import NormalDist

from . import evalset, stats

PLAN_FORMAT = "tune-verdict-plan/1"
SPAN = 9  # standard deviations of each binomial summed; the rest is below 1e-18
GRID = 1000  # gains are found to 0.1 point


class PlanError(ValueError):
    """Planning input that cannot be used, with the reason."""


class _Power:
    """Exact power for one alpha, with the log factorials and critical counts it reuses."""

    def __init__(self, alpha):
        self.alpha, self.logs, self.critical_of = alpha, [0.0, 0.0], {}

    def _log_factorial(self, n):
        while len(self.logs) <= n:
            self.logs.append(self.logs[-1] + math.log(len(self.logs)))
        return self.logs[n]

    def _pmf(self, k, n, p):
        if p >= 1.0:
            return 1.0 if k == n else 0.0
        if p <= 0.0:
            return 1.0 if k == 0 else 0.0
        return math.exp(self._log_factorial(n) - self._log_factorial(k)
                        - self._log_factorial(n - k) + k * math.log(p) + (n - k) * math.log1p(-p))

    @staticmethod
    def _bulk(n, p):
        spread = SPAN * math.sqrt(n * p * (1 - p)) + 1
        return max(0, math.floor(n * p - spread)), min(n, math.ceil(n * p + spread))

    def critical(self, k):
        """The fewest of K changed items the better run must have for p <= alpha; None when
        even all K are not enough."""
        if k not in self.critical_of:
            tail, found = 0.0, None
            start = min(k, k // 2 + math.ceil(SPAN * math.sqrt(k) / 2) + 1)  # the tail above is nil
            for x in range(start, k // 2, -1):
                tail += self._pmf(x, k, 0.5)
                if 2 * tail > self.alpha * (1 + 1e-12):
                    break
                found = x
            self.critical_of[k] = found
        return self.critical_of[k]

    def power(self, n, changed, gain):
        """Probability that the verdict names the better run, for N items."""
        better = (changed + gain) / (2 * changed)
        total = 0.0
        low, high = self._bulk(n, changed)
        for k in range(low, high + 1):
            weight, x = self._pmf(k, n, changed), self.critical(k)
            if x is None or weight == 0.0:
                continue
            total += weight * self._upper(k, better, x)
        return min(1.0, total)

    def _upper(self, k, p, x):
        """P(at least X of K) for a binomial with P, over its bulk, each term from the last."""
        if p >= 1.0:
            return 1.0
        first, last = self._bulk(k, p)
        j = max(x, first)
        if j > last:
            return 0.0
        term = self._pmf(j, k, p)
        total, ratio = term, p / (1 - p)
        for j in range(j, last):
            term *= (k - j) / (j + 1) * ratio
            total += term
        return total


_SHARED = {}


def _exact(alpha):
    if alpha not in _SHARED:
        _SHARED.clear()
        _SHARED[alpha] = _Power(alpha)
    return _SHARED[alpha]


def smallest_gain(n, changed, alpha, power):
    """The smallest gain (a share of the items, to 0.1 point) found with POWER; None when even
    a gain as large as the share changed is not."""
    exact = _exact(alpha)
    if exact.power(n, changed, changed) < power:
        return None
    low, high = 0, math.ceil(changed * GRID)
    while high - low > 1:
        middle = (low + high) // 2
        if exact.power(n, changed, min(middle / GRID, changed)) >= power:
            high = middle
        else:
            low = middle
    return min(high / GRID, changed)


def items_for(gain, changed, alpha, power, most=evalset.MAX_ITEMS):
    """The item count at which a GAIN is found with POWER (bisection; exact power wobbles a
    little from one count to the next). None when the gain is larger than the share changed or
    more than MOST items are needed."""
    if gain > changed:
        return None
    exact = _exact(alpha)
    normal = NormalDist()
    guess = ((normal.inv_cdf(1 - alpha / 2) * math.sqrt(changed)
              + normal.inv_cdf(power) * math.sqrt(changed - gain ** 2)) / gain) ** 2
    if guess >= most:
        if exact.power(most, changed, gain) < power:
            return None
        guess = most / 2
    high = min(most, max(2, int(guess * 2)))
    low = max(1, min(high - 1, int(guess / 2)))
    while low > 1 and exact.power(low, changed, gain) >= power:
        low, high = max(1, low // 2), low
    while exact.power(high, changed, gain) < power:
        if high >= most:
            return None
        low, high = high, min(most, high * 2)
    while high - low > 1:
        middle = (low + high) // 2
        if exact.power(middle, changed, gain) >= power:
            high = middle
        else:
            low = middle
    return high


def plan(items, changed=(5.0, 10.0, 20.0), runs=1, alpha=0.05, power=0.8, gain=None,
         eval_path=None):
    """The plan for ITEMS items: per share of changed items (percent), the smallest gain
    (points), and with GAIN (points) the items it needs. Alpha is split over RUNS comparisons
    as Holm's strictest step does."""
    if not items or items < 1:
        raise PlanError("give at least one item")
    each = alpha / runs
    rows = []
    for percent in changed:
        share = percent / 100
        found = smallest_gain(items, share, each, power)
        row = {"changed_percent": percent, "changed_items": round(items * share, 1),
               "smallest_gain_points": None if found is None else round(100 * found, 1)}
        if gain is not None:
            row["items_needed"] = items_for(gain / 100, share, each, power)
        rows.append(row)
    return {"format": PLAN_FORMAT, "eval": eval_path, "items": items, "alpha": alpha,
            "runs": runs, "alpha_per_comparison": each, "power": power, "gain_points": gain,
            "rows": rows, "fewest_one_way": stats.fewest_one_way(each),
            "fewest_seeds": stats.fewest_seeds(each)}


def _number(value):
    return "%g" % value


def render(result):
    out = ["%d items%s. A run beats another when the exact paired test gives p <= %s%s; "
           "the power asked is %s%%."
           % (result["items"], " in %s" % result["eval"] if result["eval"] else "",
              _number(result["alpha_per_comparison"]),
              "" if result["runs"] == 1 else " (alpha %s over %d comparisons, Holm's strictest "
              "step)" % (_number(result["alpha"]), result["runs"]),
              _number(100 * result["power"])), ""]
    head = ["Items changed", "Smallest gain found"]
    if result["gain_points"] is not None:
        head.append("Items for a %s-point gain" % _number(result["gain_points"]))
    table = [head]
    for row in result["rows"]:
        line = ["%s%% (%s items)" % (_number(row["changed_percent"]),
                                     _number(row["changed_items"])),
                "none" if row["smallest_gain_points"] is None
                else "%s points" % _number(row["smallest_gain_points"])]
        if result["gain_points"] is not None:
            needed = row["items_needed"]
            line.append("none: the gain is more than the items changed"
                        if needed is None and result["gain_points"] > row["changed_percent"]
                        else "more than %d" % evalset.MAX_ITEMS if needed is None
                        else "%d" % needed)
        table.append(line)
    widths = [max(len(r[i]) for r in table) for i in range(len(head))]
    out += ["  ".join(cell.ljust(w) for cell, w in zip(r, widths)).rstrip() for r in table]
    out += ["",
            "Items changed: items one run gets right and the other wrong. Smallest gain: the "
            "difference in score, in points, the test finds that often.",
            "This is the item noise of one pair of runs. Any gain needs at least %d changed "
            "items, all won by the same run. Judged over seeds, a setting needs %d seeds to be "
            "told apart from another setting, and %d to beat the base."
            % (result["fewest_one_way"], result["fewest_seeds"], result["fewest_one_way"])]
    return "\n".join(out) + "\n"
