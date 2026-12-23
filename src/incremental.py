"""增量更新：视频刚发布的那几天，模型多久更新一次才够？

用法：python -m src.incremental      结果写入 docs/results/incremental.json

先用 4 月 9–10 日训练，再从 11 日零点起按时间往前走。每次曝光先预测、后训练，所以打分时从没见过答案。
11–12 日用来挑学习率，成绩只看 13–15 日。挑学习率要两天：每天更新的那组到 12 日零点才第一次更新，
只看 11 日的话，六个学习率的成绩一模一样，等于没挑。
"""
import json
from pathlib import Path

import numpy as np
import torch

from src.dataset import Encoder, load
from src.metrics import gauc
from src.train import DEVICE, LONG_VIEW, build, fit_epoch, long_view_score, new_optimizer, predict, to_device

START, TUNE_END, END = 20220411, 20220413, 20220416
WAIT_MS = 5 * 60_000
MINUTE = 60_000
LRS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3)  # 每组各自挑；挑中两端的值就该再往外扩


class IncrementalTrainer:
    """拿着一个训好的模型，来一批样本就接着学一遍。

    replay 大于 0 时，每批再混入 replay 倍的旧样本，防止只记得最近的数据。

    和离线训练有两处不同，都是踩坑后改的：
    1. 归一化层的统计不再更新。一批只有几百条，又都来自最近 10 分钟，均值和方差很偏；
       原来每更新一次，预测时就按这一小批来归一化，学习率再小，打分也会变差。
    2. 不加 L2 正则。正则的梯度在 Adam 里会被放大成和学习率一样大的一步，
       这一批没出现的用户和视频，向量每次都被往 0 拉一点，两天就缩掉了六成。
    两个坑的对比实验：python -m src.prequential --pitfalls。传 freeze_norm=False、weight_decay=1e-5 就是原来的做法。
    """

    def __init__(self, model, lr, old=None, replay=0, freeze_norm=True, weight_decay=0.0):
        self.model, self.old, self.replay, self.freeze_norm = model, old, replay, freeze_norm
        self.optimizer = new_optimizer(model, lr, weight_decay=weight_decay)
        self.version = 0

    def update(self, x, y, batch=1024):
        if len(y) < 2:
            return
        if self.replay:
            x_old, y_old = self.old
            rows = torch.randint(len(y_old), (len(y) * self.replay,), device=y.device)
            x = {k: torch.cat([v, x_old[k][rows]]) for k, v in x.items()}
            y = torch.cat([y, y_old[rows]])
        fit_epoch(self.model, self.optimizer, x, y, batch, freeze_norm=self.freeze_norm)
        self.version += 1


def take(x, rows):
    return {k: v[rows] for k, v in x.items()}


def walk(trainer, events, x, y, start_ms, end_ms, every_ms):
    """从 start_ms 走到 end_ms。每 every_ms 更新一次；None 表示从不更新。返回每条曝光当时的打分。"""
    t = events["time_ms"].to_numpy()
    scores = np.full(len(t), np.nan)
    step = every_ms or (end_ms - start_ms)
    learned = np.searchsorted(t, start_ms - WAIT_MS)
    for now in range(start_ms, end_ms, step):
        if every_ms:  # 此刻标签已经定下来的样本，才能拿来训练
            ready = np.searchsorted(t, now - WAIT_MS)
            trainer.update(take(x, slice(learned, ready)), y[learned:ready])
            learned = ready
        lo, hi = np.searchsorted(t, [now, now + step])
        if hi > lo:
            scores[lo:hi] = long_view_score(predict(trainer.model, take(x, slice(lo, hi))))
    return scores


def main():
    data = load()
    events = data[0][data[0]["date"] < END].reset_index(drop=True)
    t = events["time_ms"].to_numpy()
    start_ms, tune_end_ms, end_ms = (int((np.datetime64(f"{d}"[:4] + "-" + f"{d}"[4:6] + "-" + f"{d}"[6:]).astype("datetime64[ms]").astype("int64")) - 8 * 3600_000)
                                     for d in (START, TUNE_END, END))
    # 从第一段里留出 10%，永远不训练，最后用来检查"忘没忘"
    held = (np.random.default_rng(0).random(len(t)) < 0.1) & (t < start_ms)
    before = np.flatnonzero((t < start_ms - WAIT_MS) & ~held)
    after = t >= start_ms
    later = events["date"].to_numpy() >= TUNE_END
    results = {}
    encoded = {}
    for fresh, as_of in ((True, END), (False, START)):
        encoder = Encoder(events, data[1], data[2], as_of)
        # 词表大小必须与数据无关，两种设置才能共用一个初始模型
        x, y = encoder.encode(events)
        encoded[fresh] = (encoder, to_device(x), torch.as_tensor(y, device=DEVICE))

    def pretrained(fresh, seed):
        encoder, x, y = encoded[fresh]
        torch.manual_seed(seed)
        model = build("mmoe", encoder.vocab()).to(DEVICE)
        optimizer = new_optimizer(model)
        rows = torch.as_tensor(before, device=DEVICE)
        for _ in range(2):
            fit_epoch(model, optimizer, take(x, rows), y[rows])
        return model, (take(x, rows), y[rows])

    def run(name, fresh, every, lr=1e-3, replay=0, seed=0):
        _, x, y = encoded[fresh]
        model, old = pretrained(fresh, seed)
        def memory():
            rows = np.flatnonzero(held)
            p = long_view_score(predict(model, take(x, torch.as_tensor(rows, device=DEVICE))))
            return gauc(events["user_id"].to_numpy()[rows], events["long_view"].to_numpy()[rows], p)
        old_before = memory()
        scores = walk(IncrementalTrainer(model, lr, old, replay), events, x, y, start_ms, end_ms, every)
        def score(mask):  # 模型在更新，只在同一个用户、同一个 10 分钟里比较，原因见 metrics.user_auc
            return gauc(events["user_id"].to_numpy()[mask], events["long_view"].to_numpy()[mask], scores[mask],
                        within=t[mask] // (10 * MINUTE))
        return {"tune_day": score(after & ~later), "gauc": score(after & later), "old_before": old_before, "old_after": memory()}

    plans = {
        "特征不更新，模型不更新": (False, None, 0), "特征更新，模型不更新": (True, None, 0),
        "特征更新，模型每天更新": (True, 1440 * MINUTE, 0), "特征更新，模型每 1 小时更新": (True, 60 * MINUTE, 0),
        "特征更新，模型每 10 分钟更新": (True, 10 * MINUTE, 0), "同上，再混入 1 倍旧样本": (True, 10 * MINUTE, 1)}
    for name, (fresh, every, replay) in plans.items():
        assert every is None or start_ms + every < tune_end_ms, f"{name}：挑学习率的那段时间里一次都没更新，挑不出来"
        tuned = {}
        if every is None:
            lr, runs = None, [run(name, fresh, every, 0, replay, seed) for seed in range(3)]
        else:  # 种子 0 把每个学习率都走一遍，按 11 日的成绩挑，再用另外两个种子各跑一遍
            first = {lr: run(name, fresh, every, lr, replay, 0) for lr in LRS}
            tuned = {lr: r["tune_day"] for lr, r in first.items()}
            lr = max(tuned, key=tuned.get)
            runs = [first[lr]] + [run(name, fresh, every, lr, replay, seed) for seed in (1, 2)]
        results[name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
        results[name].update(min=min(r["gauc"] for r in runs), max=max(r["gauc"] for r in runs), lr=lr,
                             tune={f"{k:g}": round(v, 5) for k, v in tuned.items()})
        r = results[name]
        print(f"{name}：学习率 {lr}，13–15 日 GAUC {r['gauc']:.4f} [{r['min']:.4f}, {r['max']:.4f}]；"
              f"旧数据 {r['old_before']:.4f} → {r['old_after']:.4f}", flush=True)
    Path("docs/results/incremental.json").write_text(json.dumps({"plans": results}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
