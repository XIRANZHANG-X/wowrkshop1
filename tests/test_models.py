"""手写的 FM 和 DIN 注意力，必须与 torch-rechub 的结果一致。"""
import unittest

import torch
from torch_rechub.basic.layers import FM as LibraryFM
from torch_rechub.models.ranking.din import ActivationUnit

from src.models.din import din_attention
from src.models.fm import fm_second_order


class FMTest(unittest.TestCase):
    def test_matches_pair_by_pair_definition(self):
        torch.manual_seed(0)
        v = torch.randn(8, 5, 4)
        slow = sum((v[:, i] * v[:, j]).sum(1) for i in range(5) for j in range(i + 1, 5))
        torch.testing.assert_close(fm_second_order(v).squeeze(1), slow, atol=1e-5, rtol=1e-5)

    def test_matches_library(self):
        torch.manual_seed(1)
        v = torch.randn(64, 16, 16)
        torch.testing.assert_close(fm_second_order(v), LibraryFM()(v), atol=1e-5, rtol=1e-5)


class DINTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.unit = ActivationUnit(8, dims=[36], activation="dice").eval()
        self.history, self.target = torch.randn(16, 20, 8), torch.randn(16, 8)
        self.mask = torch.rand(16, 20) > 0.4
        self.mask[0] = False  # 有一个用户完全没有历史

    def mine(self, history=None):
        with torch.no_grad():
            return din_attention(self.history if history is None else history, self.target, self.mask, self.unit.attention)

    def test_matches_library(self):
        with torch.no_grad():
            expected = self.unit(self.history, self.target, mask=self.mask)
        torch.testing.assert_close(self.mine(), expected, atol=1e-5, rtol=1e-5)

    def test_padding_has_no_effect_and_empty_history_is_zero(self):
        changed = torch.where(self.mask.unsqueeze(-1), self.history, torch.full_like(self.history, 9.0))
        torch.testing.assert_close(self.mine(changed), self.mine(), atol=1e-5, rtol=1e-5)
        self.assertEqual(self.mine()[0].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
