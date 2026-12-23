"""新视频冷启动：给不给试探流量，结果差多少。用法：python -m src.coldstart

这是模拟：把 500 个视频当成新发布的，"真实长播率"取自随机曝光日志，每次曝光按这个概率掷硬币。
"""
import numpy as np
import pandas as pd

from src.run_sql import connect


def simulate(true_rate, policy, rounds=400, slots=50, guarantee=30, epsilon=0.1, seed=0):
    """每轮放出 slots 次曝光。返回 (总长播率, 最好的 10% 视频中拿到至少 100 次曝光的比例, 完全没有曝光的视频比例)。"""
    rng, n = np.random.default_rng(seed), len(true_rate)
    shown, liked = np.zeros(n), np.zeros(n)
    for _ in range(rounds):
        estimate = (liked + 1) / (shown + 12)  # 先验：约 8% 的长播率
        noise = rng.random(n) * 1e-6           # 打平时随机挑
        if policy == "只推目前最好的":
            score = np.where(shown > 0, estimate, 0) + noise
            score[rng.choice(n, 1)] += 1e-3 * (shown.sum() == 0)
        elif policy == "拿 10% 流量随机试探":
            score = estimate + noise
        elif policy == f"每个新视频保 {guarantee} 次曝光":
            score = estimate + noise + (shown < guarantee)
        elif policy == "汤普森采样":
            score = rng.beta(liked + 1, shown - liked + 11)
        else:
            raise ValueError(policy)
        chosen = np.argsort(-score)[:slots]
        if policy == "拿 10% 流量随机试探":
            swap = rng.random(slots) < epsilon
            chosen[swap] = rng.integers(0, n, swap.sum())
        np.add.at(shown, chosen, 1)
        np.add.at(liked, chosen, rng.random(slots) < true_rate[chosen])
    best = np.argsort(-true_rate)[:n // 10]
    return liked.sum() / shown.sum(), (shown[best] >= 100).mean(), (shown == 0).mean()


POLICIES = ["只推目前最好的", "拿 10% 流量随机试探", "每个新视频保 30 次曝光", "汤普森采样"]


def main():
    with connect() as con:
        v = pd.read_sql_query("SELECT video_id, COUNT(*) n, SUM(long_view) k FROM events WHERE is_rand = 1 GROUP BY video_id", con)
    rate = ((v["k"] + 20 * v["k"].sum() / v["n"].sum()) / (v["n"] + 20)).to_numpy()
    for policy in POLICIES:
        runs = np.array([simulate(np.random.default_rng(s).choice(rate, 500, replace=False), policy, seed=s) for s in range(30)])
        a, b, c = runs.mean(axis=0)
        print(f"{policy:14} 长播率 {a:.1%}  好视频被捞出来 {b:.0%}  没有任何曝光的视频 {c:.0%}")


if __name__ == "__main__":
    main()
