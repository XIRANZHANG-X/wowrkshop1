"""特征有多新鲜：同一条曝光，可以用冻结的、每天零点更新的、或此刻最新的特征。

三种设置只差在"特征算到哪一刻"：
  frozen    冻结：流式评估开始（start_ms）以后不再更新；之前和 daily 一样每天零点更新
  daily     每天：算到曝光当天的零点，离线批处理每天跑一次就是这样
  realtime  实时：算到曝光的那一刻，和 Flink 链路一样

无论哪种，都只用那一刻已经知道的信息：
  - 统计要等样本定下标签，按"曝光时间 + WAIT_MS"计时，和 Flink 的慢路径一样；
  - 行为历史按"曝光时间 + 观看时长"计时，看完就知道，和快路径一样；
  - 滑动窗口每 10 分钟才更新一次，规则见 features.SlidingWindows，已和 Flink 逐条核对过。
"""
import numpy as np
import pandas as pd

from src.dataset import COUNT_EDGES, HISTORY, LABEL_NAMES, RATE_EDGES, base_vocab
from src.features import SlidingWindows, recent_history, smoothed_rate

WAIT_MS = 5 * 60_000  # 回放日志时样本等 5 分钟，和 stream.LOG 一致
HOUR_MS, DAY_MS = 3_600_000, 86_400_000
BEIJING_MS = 8 * HOUR_MS
WINDOWS = {"1h": HOUR_MS, "24h": DAY_MS}
REGIMES = ("frozen", "daily", "realtime")


def day_start_ms(date):
    """YYYYMMDD 这一天北京时间零点的毫秒时间戳。"""
    d = str(date)
    return int(np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:]}", "ms").astype("int64")) - BEIJING_MS


def midnight(time_ms):
    """每个时刻所在那一天（北京时间）的零点。"""
    t = np.asarray(time_ms, dtype=np.int64)
    return (t + BEIJING_MS) // DAY_MS * DAY_MS - BEIJING_MS


class PointInTime:
    """每个 key 的累计次数和正样本数，可以问任意时刻："at_ms 之前已经知道的有多少？"

    把（key，知道的时刻）合成一个可排序的整数，一次二分就能回答，和 features.recent_history 同一个办法。
    """

    def __init__(self, keys, known_ms, positives):
        keys, known_ms = np.asarray(keys, dtype=np.int64), np.asarray(known_ms, dtype=np.int64)
        self.base = int(known_ms.min()) if len(known_ms) else 0
        self.span = (int(known_ms.max()) if len(known_ms) else 0) - self.base + 2
        order = np.lexsort((known_ms, keys))
        self.sorted = keys[order] * self.span + known_ms[order] - self.base
        self.positives = np.concatenate([[0], np.cumsum(np.asarray(positives)[order])])

    def at(self, keys, at_ms):
        """返回 (次数, 正样本数)，只算知道的时刻严格早于 at_ms 的。"""
        keys = np.asarray(keys, dtype=np.int64) * self.span
        offset = np.clip(np.asarray(at_ms, dtype=np.int64) - self.base, 0, self.span - 1)
        first = np.searchsorted(self.sorted, keys)
        end = np.searchsorted(self.sorted, keys + offset)  # 默认 side="left"：恰好在 at_ms 知道的不算
        return end - first, self.positives[end] - self.positives[first]


class FreshEncoder:
    """把日志按三种新鲜度编码。start_ms 之前已定下的标签，用来算平滑时垫上的平均水平。"""

    def __init__(self, events, videos, users, start_ms):
        self.events, self.videos, self.users, self.start_ms = events, videos, users, int(start_ms)
        t = events["time_ms"].to_numpy(np.int64)
        ready = t + WAIT_MS
        user_ids, video_ids = events["user_id"].to_numpy(), events["video_id"].to_numpy()
        long_view, rand = events["long_view"].to_numpy(), events["is_rand"].to_numpy()
        known = ready < self.start_ms
        self.prior = {r: float(np.nan_to_num(long_view[known & (rand == r)].mean())) for r in (0, 1)}
        self.overall_prior = float(np.nan_to_num(long_view[known].mean()))
        self.video_stats = {r: PointInTime(video_ids[rand == r], ready[rand == r], long_view[rand == r]) for r in (0, 1)}
        self.user_stats = PointInTime(user_ids, ready, long_view)
        self.windows = SlidingWindows(pd.DataFrame({
            "video_id": video_ids, "ready_ms": ready, "click": events["is_click"].to_numpy(),
            "long_view": long_view, "like": events["is_like"].to_numpy()}), len(videos))
        liked = long_view == 1
        self.liked = pd.DataFrame({"user_id": user_ids[liked], "video_id": video_ids[liked],
                                   "event_ms": t[liked] + events["play_time_ms"].to_numpy(np.int64)[liked]})

    def vocab(self):
        vocab = base_vocab(self.videos, self.users)
        for name in WINDOWS:
            vocab[f"win{name}_count"], vocab[f"win{name}_rate"] = len(COUNT_EDGES) + 1, len(RATE_EDGES) + 1
        return vocab

    def feature_ms(self, regime):
        """每条曝光的特征算到哪一刻。"""
        t = self.events["time_ms"].to_numpy(np.int64)
        if regime == "realtime":
            return t
        if regime == "daily":
            return midnight(t)
        if regime == "frozen":
            return np.minimum(midnight(t), self.start_ms)
        raise ValueError(regime)

    def hot(self, regime):
        """热门榜的打分：视频在随机曝光里的长播率（平滑过），同样算到特征的那一刻。"""
        count, positive = self.video_stats[1].at(self.events["video_id"].to_numpy(), self.feature_ms(regime))
        return smoothed_rate(positive, count, self.prior[1])

    def encode(self, regime):
        e, v, u = self.events, self.videos, self.users
        at = self.feature_ms(regime)
        user_ids, video_ids = e["user_id"].to_numpy(), e["video_id"].to_numpy()
        x = {"user": user_ids + 1, "register": u["register"].to_numpy()[user_ids],
             "follow": u["follow"].to_numpy()[user_ids], "tab": e["tab"].to_numpy(), "random": e["is_rand"].to_numpy(),
             "hour": (e["time_ms"].to_numpy() // HOUR_MS + 8) % 24, "video": video_ids + 1}
        for name in ("author", "tag", "upload_type", "duration"):
            x[name] = v[name].to_numpy()[video_ids]
        count, positive = self.user_stats.at(user_ids, at)
        x["user_rate"] = np.digitize(smoothed_rate(positive, count, self.overall_prior), RATE_EDGES)
        for r, name in ((1, "random"), (0, "normal")):
            count, positive = self.video_stats[r].at(video_ids, at)
            x[f"rate_{name}"] = np.digitize(smoothed_rate(positive, count, self.prior[r]), RATE_EDGES)
            x[f"count_{name}"] = np.digitize(count, COUNT_EDGES)
        for name, size in WINDOWS.items():
            window = self.windows.lookup(video_ids, at, size)
            x[f"win{name}_count"] = np.digitize(window["exposures"], COUNT_EDGES)
            x[f"win{name}_rate"] = np.digitize(
                smoothed_rate(window["long_view"], window["exposures"], self.overall_prior), RATE_EDGES)
        history = recent_history(user_ids, at, self.liked, HISTORY)
        x.update(hist_video=history, hist_tag=np.concatenate([[0], v["tag"].to_numpy()])[history])
        return {k: np.asarray(values, dtype=np.int32) for k, values in x.items()}, e[LABEL_NAMES].to_numpy(np.float32)
