"""流式评估：每条曝光先预测、后训练，测出"特征新鲜"和"模型更新"各值多少。

用法：python -m src.prequential              完整实验，约一小时，结果写入 docs/results/prequential.json
      python -m src.prequential --smoke      只走两天、一个学习率，几分钟，检查代码能跑通
      python -m src.prequential --pitfalls   复现增量更新的两个坑，写入 docs/results/pitfalls.json

- 4 月 29 日零点之前已定下标签的样本用来预训练，之后按时间往前走到 5 月 8 日结束。
- 特征分冻结、每天、实时三种（见 freshness.py）；模型分不更新、每天零点更新、每 10 分钟更新三种。
- 每组都在头两天（4 月 29–30 日）各自挑学习率，成绩只看之后的 5 月 1–8 日。
  挑两天而不是一天：每天更新的那组，第一次更新在 4 月 30 日零点，第一天里它的学习率还没起作用。
- 成绩是随机曝光上的 GAUC，但只在同一个用户、同一个 10 分钟里比较。模型一直在更新，不同时段的分数
  来自不同版本，尺度不同；同一个 10 分钟里所有组都只有一个版本，也最像线上一次请求里给候选排序。
- 区间按用户重抽样（bootstrap），两组相减时用同一批用户，是配对比较。
- 每个用户的 AUC 另存在 data/results/prequential_users.npz，想比较别的两组时不用重跑。
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.dataset import load
from src.freshness import REGIMES, WAIT_MS, FreshEncoder, day_start_ms
from src.incremental import IncrementalTrainer, take, walk
from src.metrics import gauc, user_auc, user_bootstrap
from src.train import DEVICE, build, fit_epoch, long_view_score, new_optimizer, predict

START, TUNE_END, END, VALID_FROM = 20220429, 20220501, 20220509, 20220426
MINUTE = 60_000
BLOCK_MS = 10 * MINUTE  # 和每 10 分钟更新对齐：同一段里每组都只有一个模型版本
UPDATES = {"none": None, "daily": 1440 * MINUTE, "10min": 10 * MINUTE}
LRS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3)
SEEDS = (0, 1, 2)
MAX_EPOCHS = 8  # 原来上限是 4，FM 正好停在 4，说明还没学够
REPS = 1000
# MMoE 跑满 3×3；其他模型只比冻结和实时两种特征，看谁从新鲜特征里得益最多
ARMS = ([("mmoe", f, u) for f in REGIMES for u in UPDATES]
        + [(m, f, u) for m in ("fm", "deepfm", "din") for f in ("frozen", "realtime") for u in ("none", "10min")])
RESULT = Path("docs/results/prequential.json")
PITFALLS = Path("docs/results/pitfalls.json")
USERS = Path("data/results/prequential_users.npz")


def pretrain_features(regime):
    """冻结和每天两种特征在 4 月 29 日之前完全一样，共用一个预训练模型。"""
    return "realtime" if regime == "realtime" else "daily"


def gpu(x):
    return {k: torch.as_tensor(v, device=DEVICE) for k, v in x.items()}


class Experiment:
    def __init__(self, smoke=False):
        self.smoke, self.started = smoke, time.time()
        events, videos, users = load()
        end = TUNE_END if smoke else END
        self.events = events[events["date"] < end].reset_index(drop=True)
        e = self.events
        self.start_ms, self.end_ms = day_start_ms(START), day_start_ms(end)
        t = e["time_ms"].to_numpy()
        self.pre = np.flatnonzero(t < self.start_ms - WAIT_MS)  # 开始前已定下标签的
        self.users, self.labels = e["user_id"].to_numpy(), e["long_view"].to_numpy()
        self.block = t // BLOCK_MS
        rand, date = e["is_rand"].to_numpy() == 1, e["date"].to_numpy()
        self.tune = rand & (date >= START) & (date < TUNE_END)
        self.score = (rand & (date >= TUNE_END)) if not smoke else self.tune  # 快速检查时没有后面几天，拿头两天代替
        self.score_normal = (~rand & (date >= TUNE_END)) if not smoke else (~rand & (date >= START))
        self.fresh = FreshEncoder(e, videos, users, self.start_ms)
        self.vocab = self.fresh.vocab()
        self.x, self.y = {}, None
        for regime in REGIMES:
            x, y = self.fresh.encode(regime)
            self.x[regime], self.y = gpu(x), torch.as_tensor(y, device=DEVICE)
        self.log(f"数据 {len(e):,} 条，预训练 {len(self.pre):,} 条；挑学习率 {self.tune.sum():,} 条、计分 {self.score.sum():,} 条随机曝光")
        self.epochs, self.curves, self.pretrained = {}, {}, {}

    def log(self, text):
        print(f"[{(time.time() - self.started) / 60:5.1f} 分] {text}", flush=True)

    def pick_epochs(self, name, features):
        """4 月 26 日之前的训练，26–28 日的随机曝光上验证，决定预训练学几遍。成绩期完全不参与。"""
        e, valid_ms = self.events, day_start_ms(VALID_FROM)
        t = e["time_ms"].to_numpy()
        train = torch.as_tensor(np.flatnonzero(t < valid_ms - WAIT_MS), device=DEVICE)
        valid = np.flatnonzero((t >= valid_ms) & (t < self.start_ms) & (e["is_rand"].to_numpy() == 1))
        x, y, xv = take(self.x[features], train), self.y[train], take(self.x[features], torch.as_tensor(valid, device=DEVICE))
        torch.manual_seed(100)
        model = build(name, self.vocab).to(DEVICE)
        optimizer, curve = new_optimizer(model), []
        for _ in range(2 if self.smoke else MAX_EPOCHS):
            fit_epoch(model, optimizer, x, y)
            curve.append(gauc(self.users[valid], self.labels[valid], long_view_score(predict(model, xv))))
        self.epochs[(name, features)], self.curves[(name, features)] = int(np.argmax(curve)) + 1, curve
        self.log(f"{name} {features}：验证期 GAUC 逐遍 {[round(c, 4) for c in curve]}，取 {self.epochs[(name, features)]} 遍")

    def model(self, name, features, seed):
        """预训练好的模型。同一组（模型、特征、种子）只训练一次，存在内存里反复用。"""
        key = (name, features, seed)
        if key not in self.pretrained:
            if (name, features) not in self.epochs:
                self.pick_epochs(name, features)
            torch.manual_seed(seed)
            model = build(name, self.vocab).to(DEVICE)
            optimizer, rows = new_optimizer(model), torch.as_tensor(self.pre, device=DEVICE)
            x, y = take(self.x[features], rows), self.y[rows]
            for _ in range(self.epochs[(name, features)]):
                fit_epoch(model, optimizer, x, y)
            self.pretrained[key] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model = build(name, self.vocab).to(DEVICE)
        model.load_state_dict(self.pretrained[key])
        return model

    def run(self, name, regime, update, lr, seed):
        """走一遍，返回每条曝光当时的打分。"""
        model = self.model(name, pretrain_features(regime), seed)
        torch.manual_seed(1000 + seed)  # 训练时打乱顺序、抹掉用户编号都要用随机数
        return walk(IncrementalTrainer(model, lr), self.events, self.x[regime], self.y,
                    self.start_ms, self.end_ms, UPDATES[update])

    def gauc_on(self, mask, scores, within="block"):
        within = self.block if isinstance(within, str) else within
        return gauc(self.users[mask], self.labels[mask], scores[mask], None if within is None else within[mask])

    def user_auc_on(self, mask, scores):
        return user_auc(self.users[mask], self.labels[mask], scores[mask], self.block[mask])

    def arm(self, name, regime, update):
        """一组：先用种子 0 挑学习率，再用另外两个种子各跑一遍。"""
        tuned = {}
        if update == "none":
            lr, runs = None, [self.run(name, regime, update, 0, seed) for seed in SEEDS]
        else:
            first = {}
            for lr in LRS[2:3] if self.smoke else LRS:
                first[lr] = self.run(name, regime, update, lr, SEEDS[0])
                tuned[lr] = self.gauc_on(self.tune, first[lr])
            lr = max(tuned, key=tuned.get)
            runs = [first[lr]] + [self.run(name, regime, update, lr, seed) for seed in SEEDS[1:]]
        return lr, tuned, runs

    def hot(self, regime):
        return self.fresh.hot(regime)


def pitfalls():
    """复现两个坑：只走 4 月 29–30 日，MMoE、冻结特征、种子 0、学习率 1e-4。

    "原来"的做法：归一化层跟着小批量更新、带 L2 正则。三种算法：把两天放在一起排、只在同一天里排、
    只在同一个 10 分钟里排。另记下这两天一次都没出现的用户，向量的平均长度。
    """
    ex = Experiment(smoke=True)
    t = ex.events["time_ms"].to_numpy()
    groupings = {"across_days": None, "within_day": ex.events["date"].to_numpy(), "within_10min": ex.block}
    walked = np.unique(ex.users[t >= ex.start_ms - WAIT_MS]) + 1
    inactive = torch.as_tensor(np.setdiff1d(np.arange(1, len(ex.fresh.users) + 1), walked), device=DEVICE)

    def user_norm(model):
        return float(dict(model.named_parameters())["embedding.embed_dict.user.weight"][inactive].norm(dim=1).mean())

    rows = []
    for update, old in [("none", False), ("daily", True), ("daily", False), ("10min", True), ("10min", False)]:
        model = ex.model("mmoe", "daily", 0)
        torch.manual_seed(1000)
        trainer = IncrementalTrainer(model, 1e-4, freeze_norm=not old, weight_decay=1e-5 if old else 0.0)
        scores = walk(trainer, ex.events, ex.x["frozen"], ex.y, ex.start_ms, ex.end_ms, UPDATES[update])
        row = {"update": update, "trainer": "old" if old else "new", "inactive_user_norm": user_norm(model),
               **{name: ex.gauc_on(ex.tune, scores, within) for name, within in groupings.items()}}
        rows.append(row)
        ex.log(str(row))
    PITFALLS.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pitfalls", action="store_true")
    args = parser.parse_args()
    if args.pitfalls:
        return pitfalls()
    smoke = args.smoke
    ex = Experiment(smoke)
    arms, aucs = {}, {}
    n = None
    for name, regime, update in [("hot", f, "none") for f in REGIMES] + ARMS:
        key = f"{name}/{regime}/{update}"
        if name == "hot":
            lr, tuned, runs = None, {}, [ex.hot(regime)]
        else:
            lr, tuned, runs = ex.arm(name, regime, update)
        per_seed = [ex.user_auc_on(ex.score, s) for s in runs]
        ids, n = per_seed[0][0], per_seed[0][1]
        assert all(np.array_equal(ids, p[0]) for p in per_seed)
        aucs[key] = np.mean([p[2] for p in per_seed], axis=0)
        seeds = [float(np.average(p[2], weights=n)) for p in per_seed]
        arms[key] = {"model": name, "features": regime, "update": update, "lr": lr,
                     "tune": {f"{k:g}": round(v, 5) for k, v in tuned.items()},
                     "gauc": float(np.mean(seeds)), "seeds": seeds,
                     "gauc_normal": float(np.mean([ex.gauc_on(ex.score_normal, s) for s in runs]))}
        r = arms[key]
        ex.log(f"{key:24} 学习率 {lr}  GAUC {r['gauc']:.4f}（各种子 {[round(s, 4) for s in seeds]}）  正常曝光 {r['gauc_normal']:.4f}")

    keys = list(aucs)
    draws = user_bootstrap(n, np.vstack([aucs[k] for k in keys]), reps=REPS)
    for i, key in enumerate(keys):
        arms[key]["ci"] = [float(v) for v in np.percentile(draws[:, i], [2.5, 97.5])]

    def diff(a, b):
        d = draws[:, keys.index(a)] - draws[:, keys.index(b)]
        return {"a": a, "b": b, "diff": arms[a]["gauc"] - arms[b]["gauc"],
                "ci": [float(v) for v in np.percentile(d, [2.5, 97.5])]}

    diffs = [diff(f"{m}/realtime/{u}", f"{m}/frozen/{u}") for m, u in
             [("hot", "none"), ("fm", "10min"), ("deepfm", "10min"), ("din", "10min"), ("mmoe", "10min"),
              ("fm", "none"), ("deepfm", "none"), ("din", "none"), ("mmoe", "none")]]
    diffs += [diff(f"{m}/realtime/10min", "hot/realtime/none") for m in ("fm", "deepfm", "din", "mmoe")]
    diffs += [diff(f"mmoe/{f}/{u}", "mmoe/frozen/none") for f in REGIMES for u in UPDATES if (f, u) != ("frozen", "none")]
    diffs += [diff(f"mmoe/{f}/10min", f"mmoe/{f}/none") for f in REGIMES]
    diffs += [diff(f"mmoe/{f}/10min", f"mmoe/{f}/daily") for f in REGIMES]
    for d in diffs:
        ex.log(f"{d['a']} − {d['b']}：{d['diff']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]")
    if smoke:
        return
    RESULT.write_text(json.dumps({
        "settings": {"start": START, "tune_until": TUNE_END, "end": END, "lrs": LRS, "seeds": len(SEEDS), "reps": REPS,
                     "score_users": int(len(n)), "score_rows": int(ex.score.sum())},
        "epochs": {f"{m}/{f}": e for (m, f), e in ex.epochs.items()},
        "curves": {f"{m}/{f}": c for (m, f), c in ex.curves.items()},
        "arms": arms, "diffs": diffs}, ensure_ascii=False, indent=1), encoding="utf-8")
    USERS.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(USERS, n=n, keys=np.array(keys), aucs=np.vstack([aucs[k] for k in keys]).astype(np.float32))


if __name__ == "__main__":
    main()
