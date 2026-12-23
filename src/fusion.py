"""多目标：MMoE 对比单任务，再看融合权重怎样改变推荐流。

用法：python -m src.fusion      结果写入 docs/results/fusion.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.dataset import LABEL_NAMES, load
from src.metrics import gauc
from src.train import CUTOFF, DEVICE, build, fit_epoch, new_optimizer, predict, prepare

WEIGHTS = {"只看有效播放": (1, 0, 0), "只看长播": (0, 1, 0), "只看点赞": (0, 0, 1), "融合（1, 1, 0.3）": (1, 1, 0.3)}


def fuse(p, weights):
    """融合分 = 有效播放率^a × 长播率^b × 点赞率^c。p 的三列依次是这三个概率。

    用乘法：三个概率大小差几十倍，相加的话，点赞这种很小的数会被淹没；相乘比的是各自的相对变化。
    """
    return np.exp(np.log(np.clip(p, 1e-6, 1)) @ np.asarray(weights, dtype=float))


def top_rows(users, scores, share=0.2):
    """每个用户只留打分最高的 share 比例。"""
    df = pd.DataFrame({"u": np.asarray(users), "s": np.asarray(scores)}).sample(frac=1, random_state=0)
    by_user = df.groupby("u")["s"]
    keep = by_user.rank(ascending=False, method="first") <= np.ceil(by_user.transform("size") * share)
    return np.sort(df.index[keep])


def watch_time_scores(train, videos_n):
    """两种"看多久"的热门榜：平均观看秒数；D2Q 思路的"同时长组内排名"。"""
    t = train[(train["is_rand"] == 1) & train["duration_ms"].notna()]
    group = pd.qcut(t["duration_ms"], 20, labels=False, duplicates="drop")
    quantile = t.groupby(group)["play_time_ms"].rank(pct=True)
    n = np.bincount(t["video_id"], minlength=videos_n)
    def mean(v, prior):
        return (np.bincount(t["video_id"], weights=v, minlength=videos_n) + 20 * prior) / (n + 20)
    return mean(t["play_time_ms"], t["play_time_ms"].mean()), mean(quantile, 0.5)


def main():
    data = load()
    events = data[0]
    test = events["date"] >= CUTOFF
    encoder, x, y, xt, yt = prepare(*data, CUTOFF, test)
    random_page = ((events["is_rand"] == 1) & (events["tab"] == 1) & events["duration_ms"].notna())[test].to_numpy()
    shown = events[test][random_page].reset_index(drop=True)
    gaucs, fused = {"单任务": [], "MMoE": []}, []
    for seed in range(3):
        torch.manual_seed(seed)
        model = build("mmoe", encoder.vocab()).to(DEVICE)
        optimizer = new_optimizer(model)
        for _ in range(2):
            fit_epoch(model, optimizer, x, y)
        p = predict(model, xt)[random_page]
        fused.append(p)
        gaucs["MMoE"].append([gauc(shown["user_id"], shown[c], p[:, i]) for i, c in enumerate(LABEL_NAMES)])
        alone = []
        for i, c in enumerate(LABEL_NAMES):
            torch.manual_seed(seed)
            single = build("mmoe", encoder.vocab()).to(DEVICE)
            optimizer = new_optimizer(single)
            only = y[:, i:i + 1].expand(-1, 3)  # 三个塔学同一个目标，就等于单任务
            for _ in range(2):
                fit_epoch(single, optimizer, x, only)
            alone.append(gauc(shown["user_id"], shown[c], predict(single, xt)[random_page].mean(axis=1)))
        gaucs["单任务"].append(alone)
    tasks = {name: dict(zip(["有效播放", "长播", "点赞"], np.round(np.mean(v, axis=0), 4).tolist())) for name, v in gaucs.items()}
    print(pd.DataFrame(tasks).T)

    p = np.mean(fused, axis=0)
    seconds, quantile = watch_time_scores(events[events["date"] < CUTOFF], len(data[1]))
    scores = {name: fuse(p, w) for name, w in WEIGHTS.items()}
    scores["按平均观看秒数排"] = seconds[shown["video_id"]]
    scores["按同时长组内排名排（D2Q 思路）"] = quantile[shown["video_id"]]
    scores["不排序"] = np.zeros(len(shown))
    rows = {}
    for name, s in scores.items():
        top = shown.iloc[top_rows(shown["user_id"], s)]
        rows[name] = {"有效播放率%": top["is_click"].mean() * 100, "长播率%": top["long_view"].mean() * 100,
                      "点赞率%": top["is_like"].mean() * 100, "每次观看秒数": top["play_time_ms"].mean() / 1000,
                      "推出的视频平均时长（秒）": top["duration_ms"].mean() / 1000}
    table = pd.DataFrame(rows).T.round(2)
    pd.set_option("display.unicode.east_asian_width", True, "display.width", 200, "display.max_columns", 20)
    print(table)
    Path("docs/results/fusion.json").write_text(json.dumps({"tasks": tasks, "fusion": table.to_dict("index")}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
