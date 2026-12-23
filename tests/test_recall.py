"""召回的测试：批内负样本的损失、双塔的输出、Recall@K 怎么数。"""
import unittest

import numpy as np
import torch

from src.recall import TwoTower, hits_at, in_batch_loss, interleaved_rank, per_user

VOCAB = {"user": 10, "register": 3, "follow": 3, "video": 30, "tag": 5, "author": 6, "duration": 4, "upload_type": 4}


def cross_entropy(row, target):
    row = np.asarray(row, dtype=float)
    return -(row[target] - np.log(np.exp(row).sum()))


class InBatchLossTest(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.u = torch.nn.functional.normalize(torch.randn(3, 4, generator=g), dim=1)
        self.v = torch.nn.functional.normalize(torch.randn(3, 4, generator=g), dim=1)
        self.logits = (self.u @ self.v.T / 0.1).numpy()

    def test_other_rows_are_the_negatives(self):
        loss = in_batch_loss(self.u, self.v, torch.tensor([1, 2, 3]), torch.tensor([5, 6, 7]), temperature=0.1)
        expected = np.mean([cross_entropy(self.logits[i], i) for i in range(3)])
        self.assertAlmostEqual(loss.item(), expected, places=5)

    def test_log_q_is_subtracted_from_every_column(self):
        log_q = torch.log(torch.tensor([0.5, 0.3, 0.2]))
        loss = in_batch_loss(self.u, self.v, torch.tensor([1, 2, 3]), torch.tensor([5, 6, 7]), log_q, temperature=0.1)
        shifted = self.logits - log_q.numpy()[None, :]
        self.assertAlmostEqual(loss.item(), np.mean([cross_entropy(shifted[i], i) for i in range(3)]), places=5)

    def test_same_video_twice_is_not_a_negative(self):
        """第 0、1 行是同一个视频：对第 0 行来说，第 1 列也是它的正样本，不能当负样本。"""
        loss = in_batch_loss(self.u, self.v, torch.tensor([1, 2, 3]), torch.tensor([5, 5, 7]), temperature=0.1)
        rows = [cross_entropy(self.logits[0, [0, 2]], 0), cross_entropy(self.logits[1, [1, 2]], 0), cross_entropy(self.logits[2], 2)]
        self.assertAlmostEqual(loss.item(), np.mean(rows), places=5)

    def test_same_user_twice_is_not_a_negative(self):
        """第 0、1 行是同一个人：他也长播了第 1 列的视频，那不是他的负样本。"""
        loss = in_batch_loss(self.u, self.v, torch.tensor([1, 1, 3]), torch.tensor([5, 6, 7]), temperature=0.1)
        rows = [cross_entropy(self.logits[0, [0, 2]], 0), cross_entropy(self.logits[1, [1, 2]], 0), cross_entropy(self.logits[2], 2)]
        self.assertAlmostEqual(loss.item(), np.mean(rows), places=5)


class TwoTowerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = TwoTower(VOCAB).eval()

    def user(self, history):
        h = torch.tensor([history])
        return {"user": torch.tensor([0]), "register": torch.tensor([1]), "follow": torch.tensor([2]),
                "hist_video": h, "hist_tag": h % 5}

    def test_vectors_have_unit_length(self):
        items = {k: torch.tensor([1, 2, 3]) for k in ("video", "tag", "author", "duration", "upload_type")}
        self.assertTrue(torch.allclose(self.model.item_vec(items).norm(dim=1), torch.ones(3), atol=1e-5))
        self.assertAlmostEqual(self.model.user_vec(self.user([0, 0, 4, 9])).norm().item(), 1, places=5)

    def test_history_is_an_average_order_and_padding_do_not_matter(self):
        a = self.model.user_vec(self.user([0, 0, 4, 9]))
        b = self.model.user_vec(self.user([0, 9, 0, 4]))
        self.assertTrue(torch.allclose(a, b, atol=1e-6))

    def test_history_changes_the_user_vector(self):
        a = self.model.user_vec(self.user([0, 0, 0, 4]))
        b = self.model.user_vec(self.user([0, 0, 0, 9]))
        self.assertFalse(torch.allclose(a, b, atol=1e-3))


class RecallCountTest(unittest.TestCase):
    def test_history_is_removed_before_taking_the_top_k(self):
        scores = torch.tensor([[0.9, 0.8, 0.1, 0.5]])
        exclude = torch.tensor([[0, 1]])  # 历史里存的是编号 + 1：1 就是视频 0
        hits = hits_at(scores, torch.tensor([2]), exclude, ks=(1, 2, 3))
        np.testing.assert_array_equal(hits, [[False, False, True]])  # 去掉视频 0 之后是 1、3、2

    def test_two_channels_take_turns_and_skip_duplicates(self):
        """a 排 0,1,2,3,4,5，b 排 1,3,5,0,2,4。轮流各取一个、去掉重复：0,1,(1),3,2,5,(3),(0),4 → 0,1,3,2,5,4。"""
        a = torch.tensor([[6.0, 5, 4, 3, 2, 1]]).repeat(6, 1)
        b = torch.tensor([[3.0, 6, 2, 5, 1, 4]]).repeat(6, 1)
        none = torch.zeros(6, 1, dtype=torch.long)
        rank = interleaved_rank(a, b, torch.arange(6), none, k_max=6)
        np.testing.assert_array_equal(rank, [0, 1, 3, 2, 5, 4])

    def test_interleaving_also_removes_history(self):
        a = torch.tensor([[6.0, 5, 4, 3, 2, 1]])
        b = torch.tensor([[3.0, 6, 2, 5, 1, 4]])
        rank = interleaved_rank(a, b, torch.tensor([3]), torch.tensor([[2]]), k_max=6)  # 去掉视频 1：0,3,...
        np.testing.assert_array_equal(rank, [1])

    def test_each_user_counts_once(self):
        ids, recall = per_user(np.array([1, 2, 1]), np.array([[True], [True], [False]]))
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_allclose(recall[:, 0], [0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
