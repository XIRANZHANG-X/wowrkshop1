"""A/B 对比的区间：实验按用户分组，长播率的分母却是观看次数。"""
import unittest

import numpy as np

from src.ab import mean_interval, ratio_interval


class IntervalTest(unittest.TestCase):
    def test_mean_interval_formula(self):
        values = np.array([2.0, 4, 6, 8])
        half = 1.96 * values.std(ddof=1) / 2
        np.testing.assert_allclose(mean_interval(values), [5, 5 - half, 5 + half])

    def test_equal_views_reduce_to_mean_of_user_rates(self):
        """每人都看 4 条时，比率的区间就是"每人长播率"这组数的均值区间。"""
        long_views = np.array([0, 1, 2, 4, 1, 3])
        np.testing.assert_allclose(ratio_interval(long_views, np.full(6, 4)), mean_interval(long_views / 4))

    def test_one_user_has_no_interval(self):
        rate, low, high = ratio_interval([1], [3])
        self.assertAlmostEqual(rate, 1 / 3)
        self.assertTrue(np.isnan(low) and np.isnan(high))

    def test_user_level_interval_covers_95_percent(self):
        """同一个人的几次观看是相关的：按用户算的区间约 95% 能盖住真值；把每次观看当成独立的，区间太窄。"""
        rng = np.random.default_rng(0)
        reps, users = 2000, 300
        views = 1 + rng.poisson(8, (reps, users))
        taste = rng.beta(2, 8, (reps, users))  # 每人口味不同，平均长播率 0.2
        long_views = rng.binomial(views, taste)
        by_user = by_view = 0
        for num, den in zip(long_views, views):
            rate, low, high = ratio_interval(num, den)
            by_user += low <= 0.2 <= high
            half = 1.96 * np.sqrt(rate * (1 - rate) / den.sum())
            by_view += rate - half <= 0.2 <= rate + half
        self.assertAlmostEqual(by_user / reps, 0.95, delta=0.02)
        self.assertLess(by_view / reps, 0.90)


if __name__ == "__main__":
    unittest.main()
