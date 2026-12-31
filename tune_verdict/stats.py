# SPDX-License-Identifier: Apache-2.0
"""Paired statistics for the verdict, standard library only."""
import itertools
import math
import random

Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    # The bounds are exactly 0 and 1 at the edges; floating point would miss by one ulp.
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


def mean_interval(values, z=Z95):
    """Normal-approximation interval for the mean of continuous scores."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, mean
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    half = z * sd / math.sqrt(n)
    return mean - half, mean + half


def mcnemar(a, b):
    """Two-sided exact McNemar test on paired 0/1 scores.

    Returns (p, only_a, only_b): only_a counts items a gets right and b gets wrong."""
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    return _binomial(only_a, only_b), only_a, only_b


def _binomial(x, y):
    """Two-sided exact binomial p for x against y, each side equally likely under the null."""
    n = x + y
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(x, y) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def sign_test(diffs):
    """Two-sided exact sign test: how one-sided the differences are. Zero differences drop out."""
    return _binomial(sum(1 for d in diffs if d > 0), sum(1 for d in diffs if d < 0))


def sign_flip(a, b, rounds=10000, seed=0):
    """Two-sided paired permutation test on continuous scores: the sign of each item's
    difference is flipped at random. Seeded, so the same input gives the same p."""
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(sum(diffs))
    if observed == 0:
        return 1.0
    rng = random.Random(seed)
    hits = 0
    for _ in range(rounds):
        if abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (rounds + 1)


def grouped_flip(diffs, rounds=10000, seed=0):
    """The paired permutation test of sign_flip, drawn group by group: differences of the same
    size are flipped together as a binomial draw. The same test, and much faster when many
    differences share a size, as averages of pass/fail scores over a few seeds do."""
    groups = {}
    for d in diffs:
        if d:
            groups[abs(d)] = groups.get(abs(d), 0) + 1
    observed = abs(sum(diffs))
    if observed == 0:
        return 1.0
    sizes = list(groups.items())
    rng = random.Random(seed)
    hits = 0
    for _ in range(rounds):
        total = sum(v * (2 * bin(rng.getrandbits(c)).count("1") - c) for v, c in sizes)
        if abs(total) >= observed - 1e-9 * observed:
            hits += 1
    return (hits + 1) / (rounds + 1)


def split_test(a, b, rounds=10000, seed=0, exact_up_to=100000):
    """Two-sided permutation test on two groups of run scores: the runs are split between the
    groups every way (or at random, seeded, when there are more ways than exact_up_to), and p is
    the share of splits with a gap in means at least as large as the one observed."""
    pooled = list(a) + list(b)
    n, k = len(pooled), len(a)
    whole = sum(pooled)

    def gap(first):
        return abs(first / k - (whole - first) / (n - k))

    observed = gap(sum(a))
    if observed == 0:
        return 1.0
    floor = observed - 1e-9 * observed
    ways = math.comb(n, k)
    if ways <= exact_up_to:
        hits = sum(1 for pick in itertools.combinations(pooled, k) if gap(sum(pick)) >= floor)
        return hits / ways
    rng = random.Random(seed)
    hits = sum(1 for _ in range(rounds) if gap(sum(rng.sample(pooled, k))) >= floor)
    return (hits + 1) / (rounds + 1)


def fewest_seeds(alpha):
    """Fewest seeds in each of two settings for split_test to reach alpha at all."""
    k = 1
    while 2 / math.comb(2 * k, k) > alpha:
        k += 1
    return k


def holm(pvalues, alpha):
    """Holm's step-down correction: which of the comparisons are significant together."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    significant = [False] * len(pvalues)
    for rank, i in enumerate(order):
        if pvalues[i] > alpha / (len(pvalues) - rank):
            break
        significant[i] = True
    return significant


def fewest_one_way(alpha):
    """Fewest items, all won by the same run, for an exact McNemar test to reach alpha."""
    k = 1
    while 2 * 0.5 ** k > alpha:
        k += 1
    return k


def t_two_sided(t, df):
    """Two-sided p of Student's t, from the regularized incomplete beta function (Lentz's
    continued fraction)."""
    x = df / (df + t * t)
    if x >= 1:
        return 1.0
    if x <= 0:
        return 0.0

    def fraction(a, b, x):
        c, d = 1.0, 1 / ((1 - (a + b) * x / (a + 1)) or 1e-300)
        value = d
        for m in range(1, 1000):
            for step in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                         -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
                d = 1 / ((1 + step * d) or 1e-300)
                c = (1 + step / c) or 1e-300
                value *= d * c
            if abs(d * c - 1) < 1e-14:
                break
        return value

    a, b = df / 2, 0.5
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return min(1.0, front * fraction(a, b, x) / a)
    return max(0.0, 1 - front * fraction(b, a, 1 - x) / b)


def _variance(values):
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / (len(values) - 1)


def _repeats(runs):
    """Of one version's runs (lists of item scores): each item's mean, the variance of the
    version's mean from run to run, and the part of it that items varying on their own explain."""
    n, k = len(runs[0]), len(runs)
    items = [sum(column) / k for column in zip(*runs)]
    means = [sum(r) / n for r in runs]
    whole = sum(means) / k
    left = sum((x - items[j] - m + whole) ** 2 for r, m in zip(runs, means)
               for j, x in enumerate(r))
    return items, _variance(means) / k, left / ((k - 1) * (n - 1)) / (n * k)


def repeated(a, b):
    """Two-sided test of two versions' means, each version run twice or more on the same items
    (two or more). Returns (p, shift). The variance of the difference is the item noise plus
    whatever the runs move together beyond it (never less than nothing), as when a judge is
    stricter for a whole run; SHIFT is that second part's share. Student's t with Satterthwaite's
    degrees of freedom."""
    n = len(a[0])
    items_a, runs_a, own_a = _repeats(a)
    items_b, runs_b, own_b = _repeats(b)
    diffs = [y - x for x, y in zip(items_a, items_b)]
    gap = sum(diffs) / n
    if abs(gap) < 1e-12:
        return 1.0, 0.0
    item = _variance(diffs) / n
    runs = runs_a + runs_b
    shift = max(0.0, runs - own_a - own_b)
    total = item + shift
    if total < 1e-24:
        return 0.0, 0.0
    df = total ** 2 / (item ** 2 / (n - 1)
                       + (runs_a ** 2 / (len(a) - 1) + runs_b ** 2 / (len(b) - 1)
                          if shift else 0.0))
    return t_two_sided(abs(gap) / math.sqrt(total), max(1.0, df)), shift / total
