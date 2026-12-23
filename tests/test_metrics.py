import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from src.metrics import gauc, top_share_rate, user_auc, user_bootstrap


class GaucTest(unittest.TestCase):
    def test_perfect_reversed_and_tied_scores(self):
        users, labels = [1, 1, 1, 1], [1, 1, 0, 0]
        self.assertAlmostEqual(gauc(users, labels, [4, 3, 2, 1]), 1.0)
        self.assertAlmostEqual(gauc(users, labels, [1, 2, 3, 4]), 0.0)
        self.assertAlmostEqual(gauc(users, labels, [5, 5, 5, 5]), 0.5)

    def test_matches_sklearn_for_a_single_user(self):
        rng = np.random.default_rng(0)
        labels, scores = rng.integers(0, 2, 200), rng.integers(0, 30, 200)
        self.assertAlmostEqual(gauc(np.ones(200), labels, scores), roc_auc_score(labels, scores))

    def test_users_are_weighted_by_their_exposures(self):
        # 用户 1：2 次曝光，AUC = 1；用户 2：4 次曝光，AUC = 0。(2*1 + 4*0) / 6
        users = [1, 1, 2, 2, 2, 2]
        labels = [1, 0, 1, 0, 0, 0]
        scores = [9, 1, 1, 2, 3, 4]
        self.assertAlmostEqual(gauc(users, labels, scores), 2 / 6)

    def test_users_with_only_one_kind_of_label_are_skipped(self):
        users, labels = [1, 1, 2, 2, 3, 3], [1, 0, 0, 0, 1, 1]
        self.assertAlmostEqual(gauc(users, labels, [2, 1, 1, 2, 1, 2]), 1.0)

    def test_score_scale_of_each_user_does_not_matter(self):
        users, labels = [1, 1, 2, 2], [1, 0, 1, 0]
        self.assertAlmostEqual(gauc(users, labels, [0.2, 0.1, 102, 101]), 1.0)


class TopShareRateTest(unittest.TestCase):
    def test_takes_the_best_scored_share_of_each_user(self):
        # 每人 5 次曝光取 20%，即各取分数最高的 1 次：用户 1 命中，用户 2 没中
        users = [1] * 5 + [2] * 5
        labels = [0, 0, 1, 0, 0] + [1, 0, 0, 0, 0]
        scores = [1, 2, 9, 3, 4] + [1, 2, 9, 3, 4]
        self.assertAlmostEqual(top_share_rate(users, labels, scores, share=0.2), 0.5)

    def test_number_taken_is_rounded_up(self):
        # 3 次曝光取 20% → 0.6 → 进位取 1 次
        self.assertAlmostEqual(top_share_rate([1, 1, 1], [0, 1, 0], [1, 9, 2], share=0.2), 1.0)

    def test_ties_do_not_reward_the_row_order(self):
        # 分数全部相同、正样本全排在最前面：结果应接近总体正样本率 0.2，而不是 1.0
        labels = [1] * 2000 + [0] * 8000
        rate = top_share_rate([1] * 10000, labels, [7] * 10000, share=0.2)
        self.assertAlmostEqual(rate, 0.2, delta=0.03)


class UserAucTest(unittest.TestCase):
    def test_weighted_average_is_gauc(self):
        rng = np.random.default_rng(0)
        users, labels, scores = rng.integers(0, 50, 3000), rng.integers(0, 2, 3000), rng.random(3000)
        ids, n, auc = user_auc(users, labels, scores)
        self.assertEqual(len(ids), len(n))
        self.assertAlmostEqual(np.average(auc, weights=n), gauc(users, labels, scores))

    def test_same_labels_give_the_same_users(self):
        """两种方法只要在同一批曝光上打分，用户就一一对应，可以逐个比较。"""
        users, labels = [1, 1, 2, 2, 3, 3], [1, 0, 0, 0, 1, 0]
        a, b = user_auc(users, labels, [1, 2, 3, 4, 5, 6]), user_auc(users, labels, [6, 5, 4, 3, 2, 1])
        self.assertEqual(a[0].tolist(), [1, 3])
        self.assertEqual(a[0].tolist(), b[0].tolist())

    def test_within_blocks_only_compares_inside_each_block(self):
        """模型在更新时，不同时段的分数来自不同版本，尺度不同，只能在同一时段里比。"""
        users = [1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3]
        block = [0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1]
        labels = [1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0]
        scores = [2, 1, 1, 2, 3, 9, 9, 5, 1, 100, 0]
        ids, n, auc = user_auc(users, labels, scores, within=block)
        # 用户 1：第 0 段 AUC = 1（2 条），第 1 段 AUC = 0（3 条），合起来 0.4；
        # 用户 2：第 0 段全是正样本，跳过；用户 3：跨段才凑得出一对，不算
        self.assertEqual(ids.tolist(), [1, 2])
        self.assertEqual(n.tolist(), [5, 2])
        self.assertTrue(np.allclose(auc, [0.4, 0.0]))
        self.assertAlmostEqual(gauc(users, labels, scores, within=block), 2 / 7)


class UserBootstrapTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.n = rng.integers(5, 50, 400)
        self.aucs = np.vstack([rng.uniform(0.5, 0.9, 400), rng.uniform(0.5, 0.9, 400)])

    def test_resamples_are_centred_on_the_estimate(self):
        draws = user_bootstrap(self.n, self.aucs, reps=500)
        self.assertEqual(draws.shape, (500, 2))
        self.assertAlmostEqual(draws[:, 0].mean(), np.average(self.aucs[0], weights=self.n), delta=0.003)

    def test_identical_methods_never_differ(self):
        draws = user_bootstrap(self.n, np.vstack([self.aucs[0], self.aucs[0]]), reps=200)
        self.assertTrue(np.allclose(draws[:, 0], draws[:, 1]))

    def test_pairing_removes_what_both_methods_share(self):
        """两种方法每个用户都只差 0.01：配对后差值几乎不随抽到谁变化，单看每种方法却会晃动。"""
        draws = user_bootstrap(self.n, np.vstack([self.aucs[0], self.aucs[0] + 0.01]), reps=300)
        self.assertLess(np.std(draws[:, 1] - draws[:, 0]), 1e-9)
        self.assertGreater(np.std(draws[:, 0]), 0.003)


if __name__ == "__main__":
    unittest.main()
