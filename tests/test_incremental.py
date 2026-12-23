"""增量更新的两个坑：小批量把归一化层的统计带偏；L2 正则在 Adam 里把没出现的编号一点点抹掉。"""
import unittest

import numpy as np
import torch

from src.incremental import IncrementalTrainer
from src.train import build


def vocab():
    return {"user": 50, "video": 40, "tag": 6, "hour": 24}


def batch(rows, users=range(1, 26), seed=0):
    rng = np.random.default_rng(seed)
    x = {"user": rng.choice(list(users), rows), "video": rng.integers(1, 40, rows),
         "tag": rng.integers(1, 6, rows), "hour": rng.integers(0, 24, rows)}
    x["hist_video"], x["hist_tag"] = rng.integers(0, 40, (rows, 5)), rng.integers(0, 6, (rows, 5))
    y = rng.integers(0, 2, (rows, 3)).astype(np.float32)
    return {k: torch.as_tensor(v) for k, v in x.items()}, torch.as_tensor(y)


def norm_layers(model):
    return [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]


class IncrementalTrainerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = build("mmoe", vocab())
        self.assertTrue(norm_layers(self.model), "模型里应该有 BatchNorm，否则下面的检查没有意义")

    def test_small_batches_do_not_overwrite_normalization_statistics(self):
        before = [layer.running_mean.clone() for layer in norm_layers(self.model)]
        trainer = IncrementalTrainer(self.model, lr=1e-3)
        for seed in range(5):
            trainer.update(*batch(30, seed=seed))
        for layer, mean in zip(norm_layers(self.model), before):
            self.assertTrue(torch.equal(layer.running_mean, mean))
        self.assertEqual(trainer.version, 5)

    def test_parameters_still_learn(self):
        weights = [p.clone() for p in self.model.parameters()]
        IncrementalTrainer(self.model, lr=1e-3).update(*batch(30))
        self.assertTrue(any(not torch.equal(p, w) for p, w in zip(self.model.parameters(), weights)))

    def test_absent_ids_keep_their_embeddings(self):
        """用户 26–49 这一批没出现：只有 L2 正则的梯度，Adam 会把它放大成 lr 那么大的一步。"""
        table = dict(self.model.named_parameters())["embedding.embed_dict.user.weight"]
        absent = torch.arange(26, 50)
        before = table[absent].detach().clone()
        trainer = IncrementalTrainer(self.model, lr=1e-3)
        for seed in range(5):
            trainer.update(*batch(30, users=range(1, 26), seed=seed))
        self.assertTrue(torch.equal(table[absent].detach(), before))


if __name__ == "__main__":
    unittest.main()
