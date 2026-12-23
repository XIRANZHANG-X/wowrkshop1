"""纠偏的测试：IPS 权重怎么算，加权的损失算得对不对。"""
import unittest

import numpy as np
import torch

from src.debias import ips_weights
from src.train import loss_of


class IpsWeightsTest(unittest.TestCase):
    def test_videos_shown_as_often_as_at_random_keep_weight_one(self):
        w = ips_weights(normal_counts=np.array([10, 20, 30]), random_counts=np.array([10, 20, 30]), smoothing=0)
        np.testing.assert_allclose(w, [1, 1, 1])

    def test_over_exposed_videos_count_less(self):
        """视频 0 在正常推荐里占 80%，随机曝光里只占 50%，被旧系统多推了 1.6 倍；视频 1 少推了 2.5 倍。
        所以视频 1 的一条样本顶视频 0 的 1.6 × 2.5 = 4 条。"""
        w = ips_weights(normal_counts=np.array([80, 20]), random_counts=np.array([50, 50]), smoothing=0, clip=100)
        self.assertAlmostEqual(w[1] / w[0], 4, places=6)

    def test_weights_are_clipped_then_average_one_over_normal_exposures(self):
        normal, rand = np.array([1000, 10, 1]), np.array([10, 10, 10])
        w = ips_weights(normal, rand, smoothing=0, clip=10)
        self.assertLessEqual(w.max() / w.min(), 10 + 1e-9)
        self.assertAlmostEqual(np.average(w, weights=normal), 1.0)

    def test_never_randomly_shown_videos_get_a_finite_weight(self):
        w = ips_weights(np.array([5, 5]), np.array([0, 10]))
        self.assertTrue(np.all(np.isfinite(w)) and np.all(w > 0))


class WeightedLossTest(unittest.TestCase):
    def test_weights_scale_each_row(self):
        p, y = torch.tensor([0.9, 0.2]), torch.tensor([[0, 1, 0], [0, 0, 0]], dtype=torch.float32)
        plain = torch.nn.functional.binary_cross_entropy(p, y[:, 1], reduction="none")
        weighted = loss_of(p, y, weight=torch.tensor([2.0, 0.5]))
        self.assertAlmostEqual(weighted.item(), ((plain * torch.tensor([2.0, 0.5])).mean()).item(), places=6)
        self.assertAlmostEqual(loss_of(p, y, weight=torch.ones(2)).item(), loss_of(p, y).item(), places=6)

    def test_multi_task_weights_apply_to_all_three_targets(self):
        p, y = torch.full((2, 3), 0.3), torch.tensor([[1, 1, 0], [0, 0, 0]], dtype=torch.float32)
        self.assertAlmostEqual(loss_of(p, y, weight=torch.ones(2)).item(), loss_of(p, y).item(), places=6)


if __name__ == "__main__":
    unittest.main()
