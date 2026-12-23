"""特征新鲜度的测试：三种特征都不能用到当时还不知道的信息。"""
import unittest

import numpy as np
import pandas as pd

from src.freshness import REGIMES, WAIT_MS, FreshEncoder, PointInTime, day_start_ms

M, H, DAY = 60_000, 3_600_000, 86_400_000
START = int(day_start_ms(20220429))
N_USERS, N_VIDEOS = 20, 30


def beijing_date(time_ms):
    return pd.to_datetime(np.asarray(time_ms) + 8 * H, unit="ms").strftime("%Y%m%d").astype(int).to_numpy()


def make_events(rows=None, n=3000, seed=0):
    """4 月 27 日到 29 日的随机日志；rows 是额外加的 (user, video, 时间, is_rand, long_view, 观看毫秒)。

    随机日志里没有视频 28 和 29，留给测试自己用。
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "user_id": rng.integers(0, N_USERS, n), "video_id": rng.integers(0, N_VIDEOS - 2, n),
        "time_ms": rng.integers(START - 2 * DAY, START + DAY, n), "is_rand": rng.integers(0, 2, n),
        "long_view": rng.integers(0, 2, n), "play_time_ms": rng.integers(1_000, 120_000, n)})
    if rows:
        df = pd.concat([df, pd.DataFrame(rows, columns=df.columns)], ignore_index=True)
    df = df.sort_values("time_ms", kind="stable").reset_index(drop=True)
    df["is_click"] = df["long_view"]
    df["is_like"] = 0
    df["tab"] = 1
    df["date"] = beijing_date(df["time_ms"])
    return df


def tables(seed=1):
    rng = np.random.default_rng(seed)
    videos = pd.DataFrame({"tag": rng.integers(1, 5, N_VIDEOS), "author": rng.integers(1, 10, N_VIDEOS),
                           "upload_type": rng.integers(1, 3, N_VIDEOS), "duration": rng.integers(1, 12, N_VIDEOS)})
    users = pd.DataFrame({"register": rng.integers(1, 4, N_USERS), "follow": rng.integers(1, 4, N_USERS)})
    return videos, users


def encode(events, regime):
    return FreshEncoder(events, *tables(), START).encode(regime)[0]


def flipped(events, after_ms):
    """把 after_ms 及以后的曝光的长播标签全部反过来，模拟"未来变了"。"""
    out = events.copy()
    late = out["time_ms"] >= after_ms
    out.loc[late, "long_view"] = 1 - out.loc[late, "long_view"]
    out["is_click"] = out["long_view"]
    return out


def same_rows(a, b, rows):
    return all(np.array_equal(a[k][rows], b[k][rows]) for k in a)


class PointInTimeTest(unittest.TestCase):
    def test_counts_only_what_is_known_strictly_before(self):
        p = PointInTime(keys=[0, 0, 1], known_ms=[10, 20, 15], positives=[1, 0, 1])
        n, pos = p.at([0, 0, 0, 1, 2], [10, 11, 21, 16, 100])
        self.assertEqual(n.tolist(), [0, 1, 2, 1, 0])
        self.assertEqual(pos.tolist(), [0, 1, 1, 1, 0])

    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        keys, known, positives = rng.integers(0, 5, 300), rng.integers(0, 1000, 300), rng.integers(0, 2, 300)
        ask_keys, ask_at = rng.integers(0, 6, 200), rng.integers(-10, 1100, 200)
        n, pos = PointInTime(keys, known, positives).at(ask_keys, ask_at)
        for i, (k, t) in enumerate(zip(ask_keys, ask_at)):
            hit = (keys == k) & (known < t)
            self.assertEqual((n[i], pos[i]), (hit.sum(), positives[hit].sum()))


class FreshEncoderTest(unittest.TestCase):
    def setUp(self):
        self.events = make_events()
        self.t = self.events["time_ms"].to_numpy()

    def test_frozen_and_daily_agree_before_the_walk_starts(self):
        before = self.t < START
        self.assertTrue(same_rows(encode(self.events, "frozen"), encode(self.events, "daily"), before))

    def test_frozen_features_never_see_the_walk(self):
        changed = flipped(self.events, START)
        self.assertTrue(same_rows(encode(self.events, "frozen"), encode(changed, "frozen"), slice(None)))

    def test_daily_features_never_see_their_own_day(self):
        changed = flipped(self.events, START)  # 最后一天的标签全变了，那天的特征停在当天零点，不受影响
        self.assertTrue(same_rows(encode(self.events, "daily"), encode(changed, "daily"), slice(None)))

    def test_realtime_features_never_see_the_future(self):
        cut = START + 12 * H
        a, b = encode(self.events, "realtime"), encode(flipped(self.events, cut), "realtime")
        self.assertTrue(same_rows(a, b, self.t < cut))
        self.assertFalse(same_rows(a, b, self.t >= cut + 10 * M))  # 之后的特征确实会变，上面的检查不是空的

    def test_realtime_history_includes_todays_long_views(self):
        watched = START + H  # 用户 0 在开始后看完了视频 28，10 分钟后再刷一条
        events = make_events([(0, 28, watched, 0, 1, 30_000), (0, 29, watched + 10 * M, 0, 0, 1_000)])
        row = np.flatnonzero(events["video_id"] == 29)[0]
        self.assertIn(28 + 1, encode(events, "realtime")["hist_video"][row])  # 历史里的编号整体加 1
        self.assertNotIn(28 + 1, encode(events, "frozen")["hist_video"][row])

    def test_counts_wait_for_the_label_and_windows_wait_for_the_slide(self):
        seen = START + H
        probes = [seen + 4 * M, seen + 6 * M, seen + 11 * M]  # 样本 5 分钟后才定标签；窗口每 10 分钟更新一次
        rows = [(1, 29, seen, 1, 1, 30_000)] + [(2, 29, at, 0, 0, 1_000) for at in probes]
        events = make_events(rows)
        x = encode(events, "realtime")
        at = [np.flatnonzero((events["video_id"] == 29) & (events["time_ms"] == p))[0] for p in probes]
        self.assertEqual(x["count_random"][at].tolist(), [0, 1, 1])
        self.assertEqual(x["win1h_count"][at].tolist(), [0, 0, 1])

    def test_every_value_fits_the_vocabulary(self):
        encoder = FreshEncoder(self.events, *tables(), START)
        vocab = encoder.vocab()
        for regime in REGIMES:
            x, y = encoder.encode(regime)
            self.assertEqual(len(y), len(self.events))
            for name, values in x.items():
                size = vocab["video" if name == "hist_video" else "tag" if name == "hist_tag" else name]
                self.assertTrue(0 <= values.min() and values.max() < size, name)


class WaitTest(unittest.TestCase):
    def test_wait_matches_the_replay_pipeline(self):
        from src import stream
        self.assertEqual(WAIT_MS, stream.WAIT_MS)


if __name__ == "__main__":
    unittest.main()
