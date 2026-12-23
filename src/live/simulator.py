"""模拟用户：口味和看视频的习惯都取自真实日志的随机曝光；连着几条没看完就离开。

为什么用随机曝光：正常曝光是旧推荐系统挑过的，用户看到的本来就是他可能喜欢的，量出来的口味会偏。
每个模拟用户的口味，取自一个真实用户在 8 个类目上各自的长播率；再按视频本身的好坏调高调低。
一个人在一个类目里往往只被随机推过两三次，长播率估不准，所以不直接用平均值，而是按他的不确定性抽一个
（Beta 后验）：直接用平均值，人和人的差别会被压小一半。
离开的规则（连着 8 条没长播）日志里量不出来，是我们设定的：KuaiRand-Pure 只记了 7,583 个抽样视频，
日志里一个人连着的两条，中间可能隔着很多没记下来的视频。怎么定的 8，见 python -m src.live.patience。
"""
import numpy as np
import pandas as pd

from src.live.pool import CATEGORIES

NAMES = list(CATEGORIES.values())
LONG_VIEW_SECONDS, VALID_SECONDS = 18, 7
PATIENCE = 8         # 连着 8 条没长播就离开。真人口味不强（最爱的类目也只有约 12% 长播），定成 3 的话，
                     # 多数人还没长播过一条就走了，什么推荐方法都来不及学
MAX_VIEWS = 30       # 最多刷 30 条。每类只有 6 个视频，刷太久就没得推了
MIN_EXPOSURES = 20   # 在这 8 个类目里至少有 20 次随机曝光的真实用户，才拿来当模拟用户的口味
GRID = np.linspace(0, 1, 101)  # 分布存成 101 个分位数，抽样时按分位数插值


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class Habits:
    """口味和观看习惯。category_rate：每个类目的平均长播率；
    tastes：(真实用户数, 8) 每人每类长播率的估计（后验平均）；strength：同样形状，这个估计有多可靠（先验强度 + 曝光次数）；
    skip_seconds：没看完时看了几秒的分位数；completion：长播时看了视频几成的分位数；like_rate：长播后点赞的比例。"""

    def __init__(self, category_rate, tastes, strength, skip_seconds, completion, like_rate):
        self.category_rate, self.tastes = category_rate, np.asarray(tastes, dtype=float)
        self.strength = np.asarray(strength, dtype=float)
        self.skip_seconds, self.completion, self.like_rate = skip_seconds, completion, like_rate
        self.average = np.array([category_rate[n] for n in NAMES])
        self.favourite = [self.top(t) for t in self.tastes]

    def top(self, taste):
        """最爱哪一类：比平均用户高出最多的那一类。

        按高出多少算，不按绝对值：否则人人最爱影视，因为影视本来就容易看完。
        哪一类都不比平均高的人没有最爱（None），不能因为某一类"差得最少"就算他最爱这一类。
        """
        lift = logit(np.asarray(taste, dtype=float)) - logit(self.average)
        return NAMES[int(np.argmax(lift))] if lift.max() > 0 else None

    @classmethod
    def fit(cls, events, videos, before):
        log = events[(events["is_rand"] == 1) & (events["date"] < before)]
        tags = videos["tag_raw"].to_numpy()[log["video_id"].to_numpy()]
        keep = np.isin(tags, list(CATEGORIES))
        log = log[keep].assign(category=pd.Series(tags[keep], index=log.index[keep]).map(CATEGORIES))
        category_rate = log.groupby("category")["long_view"].mean().to_dict()
        counts = log.pivot_table(index="user_id", columns="category", values="long_view", aggfunc=["size", "sum"], fill_value=0)
        n, k = counts["size"].reindex(columns=NAMES, fill_value=0), counts["sum"].reindex(columns=NAMES, fill_value=0)
        enough = n.sum(axis=1) >= MIN_EXPOSURES
        prior = np.array([category_rate[c] for c in NAMES])
        prior_strength = cls.prior_strength(n.to_numpy(), k.to_numpy(), prior)
        n, k = n[enough].to_numpy(), k[enough].to_numpy()
        tastes = (k + prior_strength * prior) / (n + prior_strength)
        skipped, watched = log[log["long_view"] == 0], log[log["long_view"] == 1]
        skip = skipped["play_time_ms"].to_numpy() / 1000
        completion = watched["play_time_ms"].to_numpy() / videos["duration_ms"].to_numpy()[watched["video_id"].to_numpy()]
        # 有的视频没有时长，一个 NaN 就会让分位数全变成 NaN，先去掉
        return cls(category_rate, tastes, n + prior_strength, np.quantile(skip[np.isfinite(skip)], GRID),
                   np.quantile(completion[np.isfinite(completion)], GRID), float(watched["is_like"].mean()))

    @staticmethod
    def prior_strength(n, k, mean, min_exposures=3):
        """每个类目的先验强度（Beta 分布的 α+β），越大说明人和人越像。

        方法矩：观测到的长播率在人和人之间的方差 = 真实方差 + 抽样噪声。减掉噪声得到真实方差，
        再按 Beta 分布的方差 p(1−p)/(α+β+1) 换算。只用在这个类目里至少被推过 min_exposures 次的人。
        """
        out = []
        for j in range(n.shape[1]):
            use = n[:, j] >= min_exposures
            nj, kj, p = n[use, j], k[use, j], mean[j]
            observed = np.average((kj / nj - p) ** 2, weights=nj)
            true = max(observed - p * (1 - p) * len(nj) / nj.sum(), 1e-6)
            out.append(np.clip(p * (1 - p) / true - 1, 2, 200))
        return np.array(out)

    @classmethod
    def simple(cls):
        """不读日志的简化版，给测试用：每类平均 10%，每人只偏爱一个类目（60%），口味几乎没有不确定性。"""
        tastes = np.full((len(NAMES), len(NAMES)), 0.1) + np.eye(len(NAMES)) * 0.5
        return cls({n: 0.1 for n in NAMES}, tastes, np.full(tastes.shape, 1e6), np.linspace(1, 6, len(GRID)),
                   np.linspace(0.2, 1.2, len(GRID)), 0.02)

    def sample(self, rng, favourite=None, tries=100):
        """抽一个真实用户，再按他每个类目的不确定性抽一个长播率。

        给了 favourite（手机上选的"爱看某类"），只在最爱这一类的人里抽；抽出来的口味也必须还是这一类最爱，
        不是就重抽，等于"已知他最爱这一类"时的口味。抽 tries 次都不满足，就用平均值（平均值本身满足）。
        """
        rows = [i for i, f in enumerate(self.favourite) if f == favourite] if favourite else range(len(self.tastes))
        row = int(rng.choice(rows))
        t, s = self.tastes[row], self.strength[row]
        for _ in range(tries):
            taste = rng.beta(t * s, (1 - t) * s)
            if favourite is None or self.top(taste) == favourite:
                return dict(zip(NAMES, taste)), self.top(taste)
        return dict(zip(NAMES, t)), favourite


class SimulatedUser:
    def __init__(self, user_id, rng, interests=None, habits=None):
        self.user_id, self.rng, self.habits = user_id, rng, habits or Habits.simple()
        self.taste, favourite = self.habits.sample(rng, interests[0] if interests else None)
        self.interests = [favourite] if favourite else []
        self.views = self.long_views = self.play_ms = self.misses = 0

    def long_view_probability(self, category, video_rate):
        """这个人在这个类目的长播率，按视频比同类平均好多少调整（在对数几率上相加）。"""
        z = logit(self.taste[category]) + logit(video_rate) - logit(self.habits.category_rate[category])
        return float(np.clip(1 / (1 + np.exp(-z)), 0.001, 0.95))

    def watch(self, category, video_rate, seconds):
        """看一个视频，返回 (看了几秒, 是否点赞)。video_rate：这个视频在随机曝光里的长播率。"""
        rng, h = self.rng, self.habits
        if rng.random() < self.long_view_probability(category, video_rate):
            # 看几成从日志里抽；不重播，最多看完一遍，否则反馈会晚于 Flink 的等待时间
            play = float(np.clip(np.interp(rng.random(), GRID, h.completion) * seconds, LONG_VIEW_SECONDS, seconds))
            liked = bool(rng.random() < h.like_rate)
        else:
            play, liked = float(min(np.interp(rng.random(), GRID, h.skip_seconds), LONG_VIEW_SECONDS - 0.5)), False
        self.record(play)
        return play, liked

    def record(self, play_seconds):
        """记下这一条。毫秒数和发给 Kafka 的取法相同，后面用来核对 Flink 算的会话。"""
        long_view = play_seconds >= LONG_VIEW_SECONDS
        self.views += 1
        self.long_views += long_view
        self.play_ms += int(play_seconds * 1000)
        self.misses = 0 if long_view else self.misses + 1

    @property
    def leaving(self):
        return self.misses >= PATIENCE or self.views >= MAX_VIEWS


def feedback_events(play_seconds, liked):
    """这次观看会上报哪些反馈。规则与 KuaiRand 一致：看够 7 秒算有效播放，看够 18 秒算长播。"""
    events = []
    if play_seconds >= VALID_SECONDS:
        events.append("click")
    if play_seconds >= LONG_VIEW_SECONDS:
        events.append("long_view")
    if liked:
        events.append("like")
    return events
