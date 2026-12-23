"""模拟用户多有耐心：连着几条没长播就离开？用法：python -m src.live.patience

离开的规则日志里量不出来，只能设定。这里比较两种极端的推法，看耐心定成几，推荐方法才有发挥的余地：
- 随机推：最差的情况；
- 全知推：一开始就知道这个人在每个视频上的长播概率，每次推最高的。真实的推荐方法要先从行为里学，介于两者之间。
耐心太小，人还没长播过一条就走了，谁也学不到；耐心太大，两种推法的差别又被冲淡。
"""
import numpy as np

from src.dataset import load
from src.live import simulator
from src.live.pool import build_pool
from src.live.simulator import Habits, SimulatedUser
from src.train import CUTOFF


def session(user, policy, category, rate, seconds, rng):
    seen = set()
    while not user.leaving and len(seen) < len(category):
        free = [j for j in range(len(category)) if j not in seen]
        j = int(rng.choice(free)) if policy == "随机推" else max(free, key=lambda j: user.long_view_probability(category[j], rate[j]))
        seen.add(j)
        user.watch(category[j], rate[j], seconds[j])
    return user.views, user.play_ms / 1000, user.long_views / user.views


def main(users=2000):
    events, videos, _ = load()
    habits = Habits.fit(events, videos, CUTOFF)
    pool = build_pool(events, videos, CUTOFF)
    category, rate, seconds = pool["category"].to_numpy(), pool["rate"].to_numpy(), pool["seconds"].to_numpy()
    for patience in (3, 5, 8, 12):
        simulator.PATIENCE = patience
        for policy in ("随机推", "全知推"):
            rows = [session(SimulatedUser(i, np.random.default_rng([7, i]), habits=habits), policy, category, rate, seconds,
                            np.random.default_rng([7, i])) for i in range(users)]
            views, play, rate_ = np.mean(rows, axis=0)
            print(f"耐心 {patience:2d}  {policy}：每人 {views:4.1f} 条、{play:5.1f} 秒，长播率 {rate_:.1%}", flush=True)


if __name__ == "__main__":
    main()
