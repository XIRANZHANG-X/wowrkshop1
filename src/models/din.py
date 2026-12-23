"""手写 DIN 的注意力：看过的每个视频和候选视频越相关，权重越大。"""
import torch


def din_attention(history, target, mask, scorer):
    """history (批, 长度, 维度)；target (批, 维度)；mask (批, 长度)，True 表示真实行为、False 是补位。

    scorer 是一个小网络，输入 4×维度，输出 1 个权重。返回 (批, 维度) 的兴趣向量。
    权重故意不做 softmax：softmax 强制权重加起来等于 1，看过 10 个篮球视频和只看过 1 个就没区别了。
    """
    target = target.unsqueeze(1).expand_as(history)
    pairs = torch.cat([target, history, target - history, target * history], dim=-1)
    batch, length, width = pairs.shape
    weight = scorer(pairs.reshape(-1, width)).view(batch, length)
    weight = weight * mask                      # 补位不是真实行为，权重清零
    return (weight.unsqueeze(-1) * history).sum(dim=1)
