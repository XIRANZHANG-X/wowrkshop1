"""手写 FM：一阶项 + 二阶交叉项。"""
import torch
from torch import nn


def fm_second_order(v):
    """所有字段两两内积之和。v 的形状是 (批大小, 字段数, 向量长度)，返回 (批大小, 1)。

    直接两两相乘要算 字段数² 次。用恒等式  Σ<vi,vj> = ½(|Σvi|² − Σ|vi|²)，只要把字段扫一遍。
    """
    square_of_sum = v.sum(dim=1) ** 2
    sum_of_square = (v ** 2).sum(dim=1)
    return 0.5 * (square_of_sum - sum_of_square).sum(dim=1, keepdim=True)


class FM(nn.Module):
    def __init__(self, vocab_sizes, dim=16):
        """vocab_sizes：{字段名: 取值个数}"""
        super().__init__()
        self.weight = nn.ModuleDict({f: nn.Embedding(n, 1) for f, n in vocab_sizes.items()})
        self.vector = nn.ModuleDict({f: nn.Embedding(n, dim) for f, n in vocab_sizes.items()})
        self.bias = nn.Parameter(torch.zeros(1))
        for table in self.weight.values():
            nn.init.zeros_(table.weight)
        for table in self.vector.values():
            nn.init.normal_(table.weight, std=0.01)

    def forward(self, x):
        first = sum(self.weight[f](x[f]) for f in self.weight)
        second = fm_second_order(torch.stack([self.vector[f](x[f]) for f in self.vector], dim=1))
        return torch.sigmoid(self.bias + first + second).squeeze(1)
