"""把日志变成模型能吃的整数特征。离线训练和线上服务共用同一套编码，避免两边算得不一样。"""
import numpy as np
import pandas as pd

from src.features import recent_history, smoothed_rate
from src.load_data import RAW_DIR
from src.run_sql import connect

HISTORY = 20
LABEL_NAMES = ["is_click", "long_view", "is_like"]
RATE_EDGES = np.linspace(0.01, 0.6, 25)[1:-1] ** 1.5 / 0.6 ** 0.5  # 长播率大多偏低，低处切得细一些
COUNT_EDGES = np.array([1, 3, 10, 30, 60, 100, 150, 200, 300, 500, 1000, 3000])
DURATION_EDGES = np.array([7, 12, 18, 30, 45, 60, 90, 120, 180, 300]) * 1000


def codes(values):
    """类别变整数，0 留给没见过的值。"""
    return (pd.Categorical(values).codes + 1).astype(np.int64)


def load():
    """返回 (曝光表, 视频表, 用户表)，视频表和用户表的行号就是编号。"""
    with connect() as con:
        events = pd.read_sql_query("SELECT * FROM events ORDER BY time_ms, exposure_id", con)
        raw = pd.read_sql_query("SELECT * FROM videos ORDER BY video_id", con)
    tag = raw["tag"].fillna("0").str.split(",").str[0]
    duration = raw["video_duration"]
    videos = pd.DataFrame({
        "tag": codes(tag), "tag_raw": tag.astype(int), "author": codes(raw["author_id"]),
        "upload_type": codes(raw["upload_type"]),
        "duration": np.where(duration.isna(), 0, np.digitize(duration.fillna(0), DURATION_EDGES) + 1),
        "duration_ms": duration})
    users = pd.read_csv(RAW_DIR / "user_features_pure.csv").sort_values("user_id")
    users = pd.DataFrame({"register": codes(users["register_days_range"]), "follow": codes(users["follow_user_num_range"])})
    return events, videos, users


def daily_stats(events, keys, n, days, prior):
    """每个 key（视频或用户）截至每天零点的累计曝光数和长播率。返回两个 (n, 天数+1) 的数组。

    第 d 列只含第 d 天之前的数据，所以当天的样本用第 d 列不会穿越。
    """
    day = np.searchsorted(days, events["date"])
    cell = events[keys].to_numpy() * len(days) + day
    def cumulative(weights=None):
        grid = np.bincount(cell, weights=weights, minlength=n * len(days)).reshape(n, len(days))
        return np.pad(np.cumsum(grid, axis=1), ((0, 0), (1, 0)))
    count = cumulative()
    return count, smoothed_rate(cumulative(events["long_view"].to_numpy()), count, prior)


def base_vocab(videos, users):
    """每个特征有多少种取值。只看视频表和用户表，与日志无关，所以几种特征设置可以共用同一种模型结构。"""
    rate, count = len(RATE_EDGES) + 1, len(COUNT_EDGES) + 1
    return {"user": len(users) + 1, "video": len(videos) + 1, "author": videos["author"].max() + 1,
            "tag": videos["tag"].max() + 1, "upload_type": videos["upload_type"].max() + 1,
            "duration": len(DURATION_EDGES) + 2, "register": users["register"].max() + 1,
            "follow": users["follow"].max() + 1, "tab": 16, "random": 2, "hour": 24, "rate_random": rate,
            "count_random": count, "rate_normal": rate, "count_normal": count, "user_rate": rate}


class Encoder:
    """as_of 是"今天"的日期：测试期的统计和行为历史全部冻结在这天零点，和模块 1 的基线条件相同。"""

    def __init__(self, events, videos, users, as_of):
        self.videos, self.users, self.as_of = videos, users, as_of
        self.days = np.sort(events["date"].unique())
        self.last_day = int(np.searchsorted(self.days, as_of))
        past = events[events["date"] < as_of]
        self.prior = {r: past.loc[past["is_rand"] == r, "long_view"].mean() for r in (0, 1)}
        self.video_stats = {r: daily_stats(events[events["is_rand"] == r], "video_id", len(videos), self.days,
                                           np.nan_to_num(self.prior[r])) for r in (0, 1)}
        self.user_stats = daily_stats(events, "user_id", len(users), self.days, past["long_view"].mean())
        liked = events[(events["long_view"] == 1) & (events["date"] < as_of)]
        self.liked = pd.DataFrame({"user_id": liked["user_id"], "video_id": liked["video_id"],
                                   "event_ms": liked["time_ms"] + liked["play_time_ms"]})

    def vocab(self):
        return base_vocab(self.videos, self.users)

    def video_fields(self, video_ids, day_index):
        v = self.videos
        fields = {"video": video_ids + 1}
        for name in ("author", "tag", "upload_type", "duration"):
            fields[name] = v[name].to_numpy()[video_ids]
        for r, name in ((1, "random"), (0, "normal")):
            count, rate = self.video_stats[r]
            fields[f"rate_{name}"] = np.digitize(rate[video_ids, day_index], RATE_EDGES)
            fields[f"count_{name}"] = np.digitize(count[video_ids, day_index], COUNT_EDGES)
        return fields

    def history_fields(self, history):
        """history 是 (行数, HISTORY) 的视频编号+1，0 是补位。"""
        tags = np.concatenate([[0], self.videos["tag"].to_numpy()])
        return {"hist_video": history, "hist_tag": tags[history]}

    def encode(self, events):
        users, videos = events["user_id"].to_numpy(), events["video_id"].to_numpy()
        day = np.minimum(np.searchsorted(self.days, events["date"]), self.last_day)
        x = {"user": users + 1, "register": self.users["register"].to_numpy()[users],
             "follow": self.users["follow"].to_numpy()[users],
             "user_rate": np.digitize(self.user_stats[1][users, day], RATE_EDGES),
             "tab": events["tab"].to_numpy(), "random": events["is_rand"].to_numpy(),
             "hour": (events["time_ms"].to_numpy() // 3_600_000 + 8) % 24}
        x.update(self.video_fields(videos, day))
        x.update(self.history_fields(recent_history(users, events["time_ms"].to_numpy(), self.liked, HISTORY)))
        return {k: np.asarray(v, dtype=np.int32) for k, v in x.items()}, events[LABEL_NAMES].to_numpy(np.float32)
