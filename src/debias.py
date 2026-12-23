"""选择偏差：正常日志里只有旧系统挑出来的视频。先量偏了多少，再比几种训练方式，全部在随机曝光上评估。

用法：python -m src.debias      结果写入 docs/results/debias.json

几种方式用完全相同的特征，都假设平台没有随机流量：统计和行为历史只从正常曝光里算，
"是不是随机曝光"这个字段也抹掉。差别只在训练样本：
  只用正常日志   4 月 29 日之前的正常曝光
  IPS 加权       同样的样本，被旧系统偏爱的视频少算几份，被冷落的多算几份
  IPS 放宽截断   同上，权重的上下限从差 10 倍放宽到差 100 倍。看 IPS 没用是不是因为截得太狠
  混入随机曝光   再加上 4 月 22–28 日的随机曝光（只多了标签，特征还是一样）
  只用随机曝光   对照：只用那 29 万条随机曝光。和"混入"差不多的话，好处来自随机曝光本身，不是数据变多了
测试都用 4 月 29 日之后的随机曝光：它没被任何推荐系统挑过，才能看出模型是不是学偏了。
"""
import json
from pathlib import Path

import numpy as np
import torch

from src.dataset import Encoder, load
from src.metrics import user_auc, user_bootstrap
from src.train import CUTOFF, DEVICE, build, fit_epoch, long_view_score, new_optimizer, predict

MODEL, EPOCHS, SEEDS, REPS = "mmoe", 2, (0, 1, 2), 1000
RANDOM_FROM = 20220422  # 随机曝光从这天开始，量偏差时两种曝光取同一段时间
RESULT = Path("docs/results/debias.json")


def ips_weights(normal_counts, random_counts, smoothing=1.0, clip=10.0):
    """每个视频的一条样本该算几份（逆倾向分加权，IPS）。

    倾向分 = 视频在正常推荐里的占比 ÷ 在随机曝光里的占比，也就是旧系统把它推得多勤。
    权重 = 1 / 倾向分：被偏爱的视频少算，被冷落的多算，加权后的训练集就像随机曝光一样"公平"。
    - 随机曝光里每个视频先垫上 smoothing 次，从没随机曝光过的视频也有个有限的权重；
    - 截断到中位数的 1/√clip 到 √clip 倍之间，最大和最小差不过 clip 倍，否则少数视频会盖过所有样本；
    - 最后缩放到按正常曝光平均为 1，学习率不用跟着改。
    """
    normal = np.asarray(normal_counts, dtype=float)
    rand = np.asarray(random_counts, dtype=float) + smoothing
    propensity = (normal / normal.sum()) / (rand / rand.sum())
    w = 1 / np.maximum(propensity, 1e-12)
    order = np.argsort(w)
    median = w[order][np.searchsorted(np.cumsum(normal[order]), normal.sum() / 2)]
    w = np.clip(w, median / np.sqrt(clip), median * np.sqrt(clip))
    return w / np.average(w, weights=normal)


def bias_table(events, n_videos):
    """4 月 22–28 日，同一段时间里两种曝光差在哪。"""
    period = events[(events["date"] >= RANDOM_FROM) & (events["date"] < CUTOFF)]
    normal, rand = period[period["is_rand"] == 0], period[period["is_rand"] == 1]
    count = {name: np.bincount(part["video_id"], minlength=n_videos) for name, part in (("normal", normal), ("random", rand))}
    order = np.argsort(-count["normal"])
    top = {}
    for share in (0.01, 0.1):
        chosen = order[:int(round((count["normal"] > 0).sum() * share))]
        top[f"top{share:.0%}"] = {name: float(c[chosen].sum() / c.sum()) for name, c in count.items()}
    # 按正常推荐里的热度把视频分成 10 档，每档比较两种曝光的长播率
    seen = np.flatnonzero((count["normal"] > 0) & (count["random"] > 0))
    decile = np.zeros(n_videos, dtype=int)
    decile[seen] = np.searchsorted(np.quantile(count["normal"][seen], np.linspace(0.1, 0.9, 9)), count["normal"][seen], side="right")
    by_decile = []
    for d in range(10):
        videos = seen[decile[seen] == d]
        rows = {name: part[np.isin(part["video_id"], videos)] for name, part in (("normal", normal), ("random", rand))}
        by_decile.append({"decile": d + 1, "videos": int(len(videos)),
                          **{f"{name}_exposures": int(len(r)) for name, r in rows.items()},
                          **{f"{name}_long_view": float(r["long_view"].mean()) for name, r in rows.items()}})
    return {"rows": {"normal": int(len(normal)), "random": int(len(rand))},
            "long_view": {"normal": float(normal["long_view"].mean()), "random": float(rand["long_view"].mean())},
            "top": top, "by_decile": by_decile}


def main():
    events, videos, users = load()
    table = bias_table(events, len(videos))
    print("同一段时间：正常推荐长播率 {normal:.1%}，随机曝光 {random:.1%}".format(**table["long_view"]))
    for name, t in table["top"].items():
        print(f"正常推荐里最热的 {name[3:]} 视频：占正常曝光 {t['normal']:.1%}，占随机曝光 {t['random']:.1%}")
    normal_log = events[events["is_rand"] == 0]
    encoder = Encoder(normal_log, videos, users, CUTOFF)  # 统计和历史只从正常曝光里算
    x, y = encoder.encode(events)
    for name in ("rate_random", "count_random", "random"):
        x[name][:] = 0
    before, rand = events["date"].to_numpy() < CUTOFF, events["is_rand"].to_numpy() == 1
    test = ~before & rand
    pre = events[before]
    counts = (np.bincount(pre.loc[pre["is_rand"] == 0, "video_id"], minlength=len(videos)),
              np.bincount(pre.loc[pre["is_rand"] == 1, "video_id"], minlength=len(videos)))
    w_rows = {clip: ips_weights(*counts, clip=clip)[events["video_id"].to_numpy()] for clip in (10.0, 100.0)}
    quantiles = {clip: [float(np.quantile(w[before & ~rand], q)) for q in (0.1, 0.5, 0.9)] for clip, w in w_rows.items()}
    for clip, q in quantiles.items():
        print(f"IPS 权重（上下限差 {clip:.0f} 倍）：按样本算，10% 分位 {q[0]:.2f}，中位数 {q[1]:.2f}，90% 分位 {q[2]:.2f}", flush=True)
    x_gpu, y_gpu = {k: torch.as_tensor(v, device=DEVICE) for k, v in x.items()}, torch.as_tensor(y, device=DEVICE)  # 存 int32，每批再转
    x_test = {k: v[torch.as_tensor(np.flatnonzero(test), device=DEVICE)] for k, v in x_gpu.items()}
    users_test, labels_test = events["user_id"].to_numpy()[test], events["long_view"].to_numpy()[test]
    plans = {"normal_only": (before & ~rand, None), "ips": (before & ~rand, w_rows[10.0]),
             "ips_clip100": (before & ~rand, w_rows[100.0]), "with_random": (before, None), "random_only": (before & rand, None)}
    results, aucs, n = {}, {}, None
    for name, (rows, w_row) in plans.items():
        index = torch.as_tensor(np.flatnonzero(rows), device=DEVICE)
        xs, ys = {k: v[index] for k, v in x_gpu.items()}, y_gpu[index]
        ws = None if w_row is None else torch.as_tensor(w_row[rows], dtype=torch.float32, device=DEVICE)
        per_seed = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = build(MODEL, encoder.vocab()).to(DEVICE)
            optimizer = new_optimizer(model)
            for _ in range(EPOCHS):
                fit_epoch(model, optimizer, xs, ys, weight=ws)
            per_seed.append(user_auc(users_test, labels_test, long_view_score(predict(model, x_test))))
        n = per_seed[0][1]
        aucs[name] = np.mean([p[2] for p in per_seed], axis=0)
        seeds = [float(np.average(p[2], weights=n)) for p in per_seed]
        results[name] = {"train_rows": int(rows.sum()), "gauc": float(np.mean(seeds)), "seeds": seeds}
        print(f"{name:12} 训练 {rows.sum():,} 条  随机曝光上 GAUC {results[name]['gauc']:.4f}  各种子 {[round(s, 4) for s in seeds]}", flush=True)
    keys = list(aucs)
    draws = user_bootstrap(n, np.vstack([aucs[k] for k in keys]), reps=REPS)
    for i, key in enumerate(keys):
        results[key]["ci"] = [float(v) for v in np.percentile(draws[:, i], [2.5, 97.5])]
        if key != "normal_only":
            d = draws[:, i] - draws[:, 0]
            results[key]["vs_normal_only"] = [results[key]["gauc"] - results["normal_only"]["gauc"],
                                              *[float(v) for v in np.percentile(d, [2.5, 97.5])]]
            print(f"{key} − normal_only：{results[key]['vs_normal_only'][0]:+.4f} "
                  f"[{results[key]['vs_normal_only'][1]:+.4f}, {results[key]['vs_normal_only'][2]:+.4f}]")
    RESULT.write_text(json.dumps({"bias": table, "ips_weight_quantiles": {f"clip{c:.0f}": q for c, q in quantiles.items()},
                                  "test_rows": int(test.sum()), "test_users": int(len(n)), "plans": results},
                                 ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
