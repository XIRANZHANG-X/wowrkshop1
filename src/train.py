"""训练排序模型，和模块 1 的基线放在同一把尺子上比。

用法：python -m src.train             三个随机种子的完整对比（写入 docs/results/ranking.json）
      python -m src.train --save      训练线上演示要用的模型，存到 data/models/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models.multi_task import MMOE
from torch_rechub.models.ranking import DIN, DeepFM

from src.dataset import LABEL_NAMES, Encoder, load
from src.metrics import gauc, top_share_rate
from src.models.fm import FM

CUTOFF, VALID_FROM = 20220429, 20220426
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DIR = Path("data/models")
LONG_VIEW = LABEL_NAMES.index("long_view")
DIM = 16


def build(name, vocab):
    sparse = [SparseFeature(f, int(n), DIM) for f, n in vocab.items()]
    mlp = {"dims": [128, 64], "dropout": 0.2}
    if name == "fm":
        return FM({f: int(n) for f, n in vocab.items()}, DIM)
    if name == "deepfm":
        return DeepFM(sparse, sparse, mlp)
    if name == "din":
        target = [f for f in sparse if f.name in ("video", "tag")]
        history = [SequenceFeature(f"hist_{f.name}", f.vocab_size, DIM, "concat", shared_with=f.name, padding_idx=0)
                   for f in target]
        context = [f for f in sparse if f.name not in ("video", "tag")]
        return DIN(context, history, target, mlp, {"dims": [36], "activation": "dice"})
    if name == "mmoe":
        # 行为历史取平均放进来，三个任务共享
        history = [SequenceFeature(f"hist_{f}", int(vocab[f]), DIM, "mean", shared_with=f, padding_idx=0) for f in ("video", "tag")]
        return MMOE(sparse + history, ["classification"] * 3, 4, {"dims": [128, 64], "dropout": 0.2}, [{"dims": [32]}] * 3)
    raise ValueError(name)


def to_device(x):
    return {k: torch.as_tensor(v, device=DEVICE).long() for k, v in x.items()}


def loss_of(output, y, weight=None):
    """单任务模型只学长播；MMoE 三个目标的损失相加。weight 是每条样本算几份（纠偏用，见 debias.py），不给就都是 1。"""
    if output.dim() == 1:
        loss = torch.nn.functional.binary_cross_entropy(output, y[:, LONG_VIEW], reduction="none")
    else:
        loss = torch.nn.functional.binary_cross_entropy(output, y, reduction="none").sum(dim=1)
    return (loss if weight is None else loss * weight).mean()


def new_optimizer(model, lr=1e-3, weight_decay=1e-5):
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


def fit_epoch(model, optimizer, x, y, batch=4096, id_dropout=0.1, freeze_norm=False, weight=None):
    """把数据打乱学一遍。x、y 已在显存里；x 可以存成 int32 省显存，每批再转成模型要的 int64。

    id_dropout：随机把一部分用户编号抹成 0。这样编号 0 也学到了参数，线上来了新用户就用它。
    freeze_norm：归一化层（BatchNorm）沿用已有的均值和方差，既不用这一批的，也不更新。增量更新时要打开，见 incremental.py。
    """
    model.train()
    if freeze_norm:
        for layer in model.modules():
            if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
                layer.eval()
    order = torch.randperm(len(y), device=y.device)
    for start in range(0, len(y), batch):
        rows = order[start:start + batch]
        if len(rows) < 2:  # 归一化层至少要两行
            continue
        part = {k: v[rows].long() for k, v in x.items()}
        part["user"] = part["user"].masked_fill(torch.rand(len(rows), device=y.device) < id_dropout, 0)
        loss = loss_of(model(part), y[rows], None if weight is None else weight[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


@torch.no_grad()
def predict(model, x, batch=65536):
    model.eval()
    n = len(x["user"])
    return torch.cat([model({k: v[i:i + batch].long() for k, v in x.items()}) for i in range(0, n, batch)]).cpu().numpy()


def long_view_score(p):
    return p if p.ndim == 1 else p[:, LONG_VIEW]


def prepare(events, videos, users, as_of, test):
    """在 as_of 零点建特征：之前的是训练集，test 筛出的是测试集。"""
    encoder = Encoder(events, videos, users, as_of)
    past = events["date"] < as_of
    x, y = encoder.encode(events[past])
    x_test, y_test = encoder.encode(events[test])
    return encoder, to_device(x), torch.as_tensor(y, device=DEVICE), to_device(x_test), y_test


def score_table(events, p, y):
    result = {}
    for flag, name in ((1, "random"), (0, "normal")):
        m = events["is_rand"].to_numpy() == flag
        u, s, t = events["user_id"].to_numpy()[m], long_view_score(p)[m], y[m, LONG_VIEW]
        result[f"gauc_{name}"], result[f"top20_{name}"] = gauc(u, t, s), top_share_rate(u, t, s)
    return result


def pick_epochs(data, names, max_epochs=4):
    """只看 4 月 26–28 日，决定每个模型学几遍。测试期不参与。"""
    events = data[0]
    valid = (events["date"] >= VALID_FROM) & (events["date"] < CUTOFF)
    encoder, x, y, xv, yv = prepare(*data, VALID_FROM, valid)
    best = {}
    for name in names:
        torch.manual_seed(100)
        model = build(name, encoder.vocab()).to(DEVICE)
        optimizer, curve = new_optimizer(model), []
        for _ in range(max_epochs):
            fit_epoch(model, optimizer, x, y)
            curve.append(score_table(events[valid], predict(model, xv), yv)["gauc_random"])
        best[name] = int(np.argmax(curve)) + 1
        print(f"  {name}: 验证期 GAUC 逐遍 {[round(c, 4) for c in curve]}，取 {best[name]} 遍", flush=True)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    save = parser.parse_args().save
    names, data = ["fm", "deepfm", "din", "mmoe"], load()
    epochs = pick_epochs(data, names)
    test = data[0]["date"] >= CUTOFF
    encoder, x, y, xt, yt = prepare(*data, CUTOFF, test)
    results = {}
    for name in names:
        runs = []
        for seed in range(1 if save else 3):
            torch.manual_seed(seed)
            model = build(name, encoder.vocab()).to(DEVICE)
            optimizer = new_optimizer(model)
            for _ in range(epochs[name]):
                fit_epoch(model, optimizer, x, y)
            runs.append(score_table(data[0][test], predict(model, xt), yt))
            if save:
                MODEL_DIR.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), MODEL_DIR / f"{name}.pt")
        results[name] = {k: {"mean": float(np.mean([r[k] for r in runs])), "min": float(min(r[k] for r in runs)),
                             "max": float(max(r[k] for r in runs))} for k in runs[0]}
        results[name]["epochs"] = epochs[name]
        r = results[name]
        print(f"{name:7} 前20%长播率 {r['top20_random']['mean']:.1%}  GAUC 随机 {r['gauc_random']['mean']:.4f} "
              f"[{r['gauc_random']['min']:.4f}, {r['gauc_random']['max']:.4f}]  正常 {r['gauc_normal']['mean']:.4f}", flush=True)
    if not save:
        Path("docs/results").mkdir(exist_ok=True)
        Path("docs/results/ranking.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
