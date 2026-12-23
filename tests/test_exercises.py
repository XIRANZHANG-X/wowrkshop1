"""练习 5–7 的验收，同时验证 src 里的实现。练习由 exercises/check.py 替换下面三个函数后再跑。"""
import unittest

import numpy as np
import pandas as pd

from src.ab import aa_false_alarm, users_per_group
from src.features import SlidingWindows
from src.incremental import WAIT_MS, walk


def window_count(ready_ms, now_ms, size_ms, slide_ms):
    table = pd.DataFrame({"ready_ms": ready_ms, "video_id": 0, "click": 0, "long_view": 0, "like": 0})
    return int(SlidingWindows(table, 1, slide_ms).lookup([0], [now_ms], size_ms)["exposures"][0])


def plan_updates(times, start, end, every, wait):
    """跑一遍真正的 walk，把它每步训练、预测了哪些下标记下来。"""
    import src.incremental as module
    steps = []

    class Spy:
        model = None

        def update(self, x, y):
            steps.append([x["i"].tolist(), []])

    def record(model, x):
        steps[-1][1] = x["i"].tolist()
        return np.zeros(len(x["i"]))

    original, module.predict = module.predict, record
    try:
        scale = WAIT_MS // wait
        i = np.arange(len(times))
        walk(Spy(), pd.DataFrame({"time_ms": np.array(times) * scale}), {"i": i}, i, start * scale, end * scale, every * scale)
    finally:
        module.predict = original
    return [tuple(s) for s in steps]


class WindowTest(unittest.TestCase):
    def test_only_finished_windows_count(self):
        ready = [5, 12, 19, 20, 31]
        self.assertEqual([window_count(ready, now, 20, 10) for now in (9, 10, 19, 20, 29, 30, 40)], [0, 1, 1, 3, 3, 3, 2])


class UpdatePlanTest(unittest.TestCase):
    def test_train_then_predict_without_peeking(self):
        times = [90, 96, 101, 104, 108, 112, 118, 119]
        plan = [(list(a), list(b)) for a, b in plan_updates(times, start=100, end=120, every=10, wait=5)]
        self.assertEqual(plan, [([], [2, 3, 4]), ([1, 2, 3], [5, 6, 7])])


class SampleSizeTest(unittest.TestCase):
    def test_known_value_and_scaling(self):
        self.assertEqual(users_per_group(1, 0.1), 1570)
        self.assertAlmostEqual(users_per_group(1, 0.05) / users_per_group(1, 0.1), 4, delta=0.01)

    def test_identical_groups_rarely_alarm(self):
        rate = aa_false_alarm(np.random.default_rng(0).exponential(size=2000), repeats=1000)
        self.assertTrue(0.03 < rate < 0.07, rate)


if __name__ == "__main__":
    unittest.main()
