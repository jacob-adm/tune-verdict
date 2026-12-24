# SPDX-License-Identifier: Apache-2.0
"""The statistics give the textbook values."""
import math
import random
import unittest

from tune_verdict import stats


class StatsTest(unittest.TestCase):

    def test_wilson_at_the_edges(self):
        # Upper bound for 0 of n is z^2 / (n + z^2).
        low, high = stats.wilson(0, 10)
        self.assertEqual(low, 0.0)
        self.assertAlmostEqual(high, 3.8415 / 13.8415, places=4)
        low, high = stats.wilson(10, 10)
        self.assertAlmostEqual(low, 10 / 13.8415, places=4)
        self.assertEqual(high, 1.0)

    def test_four_of_four_is_compatible_with_a_coin_flip(self):
        low, _ = stats.wilson(4, 4)
        self.assertAlmostEqual(low, 0.510, places=3)

    def test_mcnemar_exact_values(self):
        # Two-sided exact test: 2 * P(X <= 2) for X ~ Binomial(10, 0.5) = 112 / 1024.
        p, only_a, only_b = stats.mcnemar([1] * 8 + [0] * 2 + [1] * 5, [0] * 8 + [1] * 2 + [1] * 5)
        self.assertEqual((only_a, only_b), (8, 2))
        self.assertAlmostEqual(p, 112 / 1024)
        self.assertEqual(stats.mcnemar([1] * 6, [0] * 6)[0], 2 * 0.5 ** 6)
        self.assertEqual(stats.mcnemar([1] * 5, [0] * 5)[0], 2 * 0.5 ** 5)
        self.assertEqual(stats.mcnemar([1, 0, 1], [1, 0, 1])[0], 1.0)

    def test_mcnemar_handles_thousands_of_discordant_items(self):
        p, _, _ = stats.mcnemar([1] * 3000 + [0] * 2900, [0] * 3000 + [1] * 2900)
        self.assertTrue(0 < p < 1)

    def test_fewest_one_way(self):
        self.assertEqual(stats.fewest_one_way(0.05), 6)
        self.assertEqual(stats.fewest_one_way(0.01), 8)

    def test_holm_stops_at_the_first_comparison_it_cannot_reject(self):
        self.assertEqual(stats.holm([0.01, 0.04, 0.03], 0.05), [True, False, False])
        self.assertEqual(stats.holm([0.01, 0.02, 0.04], 0.05), [True, True, True])

    def test_sign_flip_is_seeded_and_sees_a_real_shift(self):
        a = [0.9, 0.8, 0.95, 0.85, 0.9, 0.88, 0.92, 0.91, 0.87, 0.93] * 3
        b = [x - 0.2 for x in a]
        self.assertLess(stats.sign_flip(a, b), 0.001)
        self.assertEqual(stats.sign_flip(a, a), 1.0)
        noisy = [x + (0.05 if i % 2 else -0.05) for i, x in enumerate(a)]
        self.assertEqual(stats.sign_flip(a, noisy, seed=3), stats.sign_flip(a, noisy, seed=3))
        self.assertGreater(stats.sign_flip(a, noisy), 0.05)

    def test_mean_interval_covers_the_mean(self):
        low, high = stats.mean_interval([0.2, 0.4, 0.6, 0.8])
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)


if __name__ == "__main__":
    unittest.main()


try:
    import numpy
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None


@unittest.skipUnless(scipy_stats, "needs SciPy (CI installs it for this check)")
class AgreesWithSciPyTest(unittest.TestCase):
    """The hand-written statistics give SciPy's answers on thousands of seeded random inputs."""

    def test_exact_mcnemar_is_scipys_two_sided_binomial_test(self):
        rng = random.Random(1)
        for _ in range(5000):
            x, y = rng.randint(0, 400), rng.randint(0, 400)
            if x + y == 0:
                continue
            p, _, _ = stats.mcnemar([1] * x + [0] * y, [0] * x + [1] * y)
            expected = scipy_stats.binomtest(x, x + y, 0.5).pvalue
            self.assertTrue(math.isclose(p, expected, rel_tol=1e-9, abs_tol=1e-300), (x, y, p, expected))

    def test_wilson_is_scipys_wilson_interval(self):
        rng = random.Random(2)
        for _ in range(5000):
            n = rng.randint(1, 5000)
            k = rng.randint(0, n)
            ci = scipy_stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
            low, high = stats.wilson(k, n)
            self.assertAlmostEqual(low, ci.low, delta=1e-9, msg=(k, n))
            self.assertAlmostEqual(high, ci.high, delta=1e-9, msg=(k, n))

    def test_sign_flip_is_within_its_resolution_of_the_exact_paired_test(self):
        rng = random.Random(3)
        for _ in range(100):
            n = rng.randint(4, 12)
            a = [round(rng.random(), 2) for _ in range(n)]
            b = [round(min(1.0, max(0.0, v + rng.gauss(0.1, 0.2))), 2) for v in a]
            if sum(a) == sum(b):
                continue
            exact = scipy_stats.permutation_test(
                (numpy.array(a), numpy.array(b)), lambda x, y, axis: numpy.sum(x - y, axis=axis),
                permutation_type="samples", n_resamples=numpy.inf).pvalue
            p = stats.sign_flip(a, b)
            resolution = 5 * math.sqrt(exact * (1 - exact) / 10000) + 1 / 10001
            self.assertLessEqual(abs(p - exact), resolution, (a, b, p, exact))

    def test_split_test_is_scipys_exact_permutation_test(self):
        rng = random.Random(4)
        for _ in range(300):
            k = rng.randint(2, 7)
            a = [round(rng.random(), 3) for _ in range(k)]
            b = [round(rng.random() + rng.choice((0, 0.3)), 3) for _ in range(k)]
            exact = scipy_stats.permutation_test(
                (numpy.array(a), numpy.array(b)),
                lambda x, y, axis: numpy.mean(x, axis=axis) - numpy.mean(y, axis=axis),
                permutation_type="independent", n_resamples=numpy.inf).pvalue
            p = stats.split_test(a, b)
            self.assertTrue(math.isclose(p, min(1.0, exact), rel_tol=1e-9), (a, b, p, exact))
