"""滑动窗口和行为序列的测试，重点是防止特征穿越。"""
import unittest

import numpy as np
import pandas as pd

from src.features import SlidingWindows, recent_history, smoothed_rate

M = 60_000


def samples(*rows):
    """每行：(video_id, ready 分钟, click, long_view, like)"""
    df = pd.DataFrame(list(rows), columns=["video_id", "ready_ms", "click", "long_view", "like"])
    df["ready_ms"] *= M
    return df


def brute_force(df, video, at_ms, size_ms, slide_ms=10 * M):
    end = at_ms // slide_ms * slide_ms
    hit = df[(df.video_id == video) & (df.ready_ms >= end - size_ms) & (df.ready_ms < end)]
    return len(hit), int(hit.long_view.sum())


class SlidingWindowsTest(unittest.TestCase):
    def setUp(self):
        self.w = SlidingWindows(samples((0, 5, 1, 1, 0), (0, 12, 1, 0, 0), (1, 12, 0, 0, 0)), n_videos=2)

    def at(self, video, minute, size=60):
        got = self.w.lookup([video], [minute * M], size * M)
        return int(got["exposures"][0]), int(got["long_view"][0])

    def test_unfinished_window_is_invisible(self):
        self.assertEqual(self.at(0, 9), (0, 0))
        self.assertEqual(self.at(0, 10), (1, 1))
        self.assertEqual(self.at(0, 19), (1, 1))
        self.assertEqual(self.at(0, 20), (2, 1))

    def test_old_samples_leave_the_window(self):
        self.assertEqual(self.at(0, 69), (2, 1))
        self.assertEqual(self.at(0, 70), (1, 0))
        self.assertEqual(self.at(0, 500), (0, 0))

    def test_videos_do_not_mix_and_early_lookup_is_empty(self):
        self.assertEqual(self.at(1, 20), (1, 0))
        self.assertEqual(self.at(1, -500), (0, 0))

    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        df = samples(*[(rng.integers(3), rng.integers(600), 0, rng.integers(2), 0) for _ in range(400)])
        w = SlidingWindows(df, 3)
        for _ in range(200):
            v, t, size = int(rng.integers(3)), int(rng.integers(700)) * M, int(rng.choice([60, 120])) * M
            got = w.lookup([v], [t], size)
            self.assertEqual((int(got["exposures"][0]), int(got["long_view"][0])), brute_force(df, v, t, size))

    def test_future_samples_cannot_change_the_past(self):
        rng = np.random.default_rng(1)
        df = samples(*[(rng.integers(3), rng.integers(600), 0, rng.integers(2), 0) for _ in range(400)])
        now, future = 300 * M, df.ready_ms >= 300 * M
        changed = df.copy()
        changed.loc[future, "long_view"] = 1 - changed.loc[future, "long_view"]
        changed.loc[future, "video_id"] = 0
        a, b = (SlidingWindows(d, 3).lookup([0, 1, 2], [now] * 3, 120 * M) for d in (df, changed))
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])


class HistoryTest(unittest.TestCase):
    liked = pd.DataFrame({"user_id": [1, 1, 1, 2], "video_id": [7, 8, 9, 5], "event_ms": [10, 20, 30, 5]})

    def test_most_recent_last_and_left_padded(self):
        got = recent_history([1, 1, 2, 3, 1], [25, 100, 100, 100, 5], self.liked, 2)
        self.assertEqual(got.tolist(), [[8, 9], [9, 10], [0, 6], [0, 0], [0, 0]])

    def test_event_at_the_same_moment_is_not_visible(self):
        self.assertEqual(recent_history([1], [10], self.liked, 2).tolist(), [[0, 0]])


class RateTest(unittest.TestCase):
    def test_few_exposures_stay_near_the_prior(self):
        self.assertAlmostEqual(smoothed_rate(0, 0, 0.1), 0.1)
        self.assertAlmostEqual(smoothed_rate(1, 1, 0.1), 3 / 21)


if __name__ == "__main__":
    unittest.main()
