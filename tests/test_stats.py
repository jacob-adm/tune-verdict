# SPDX-License-Identifier: Apache-2.0
"""The statistics give the textbook values."""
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
