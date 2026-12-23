"""练习 1 的验收测试。运行：python -m unittest tests.test_samples -v"""
import unittest

import pandas as pd

from src.samples import join_samples

WINDOW = 5_000  # 等 5 秒
COLUMNS = ["exposure_id", "user_id", "video_id", "exposure_ms", "click", "long_view", "like", "ready_ms"]


def exposures():
    # 行序故意不按编号排
    return pd.DataFrame({
        "exposure_id": [3, 1, 2],
        "user_id": [11, 10, 10],
        "video_id": [100, 100, 101],
        "exposure_ms": [3_000, 1_000, 2_000],
    })


def join(*feedbacks):
    """feedbacks：每个是 (exposure_id, event, event_ms)"""
    stream = pd.DataFrame(list(feedbacks), columns=["exposure_id", "event", "event_ms"])
    return join_samples(exposures(), stream, WINDOW)


def labels(samples, exposure_id):
    row = samples[samples["exposure_id"] == exposure_id].iloc[0]
    return int(row["click"]), int(row["long_view"]), int(row["like"])


class JoinSamplesTest(unittest.TestCase):
    def test_1_one_row_per_exposure(self):
        """每条曝光一行，列名和行序都与约定一致"""
        samples = join((1, "click", 1_500), (1, "long_view", 2_500))
        self.assertEqual(list(samples.columns), COLUMNS)
        self.assertEqual(samples["exposure_id"].tolist(), [3, 1, 2])

    def test_2_each_feedback_sets_its_own_label(self):
        """及时到达的反馈只影响自己那条曝光、自己那个标签"""
        samples = join((1, "click", 1_500), (1, "long_view", 2_500), (3, "like", 4_000))
        self.assertEqual(labels(samples, 1), (1, 1, 0))
        self.assertEqual(labels(samples, 3), (0, 0, 1))

    def test_3_no_feedback_means_negative(self):
        """没有任何反馈的曝光要保留，标签全是 0"""
        self.assertEqual(labels(join((1, "click", 1_500)), 2), (0, 0, 0))

    def test_4_late_feedback_is_ignored_but_the_exposure_stays(self):
        """反馈全部迟到的曝光也要保留，标签全是 0"""
        samples = join((2, "click", 7_001))
        self.assertEqual(len(samples), 3)
        self.assertEqual(labels(samples, 2), (0, 0, 0))

    def test_5_feedback_exactly_at_the_deadline_counts(self):
        """刚好在窗口结束那一毫秒到达，算数"""
        self.assertEqual(labels(join((2, "click", 7_000)), 2), (1, 0, 0))

    def test_6_repeated_feedback_does_not_add_rows(self):
        """同一个反馈上报两次，仍然只有一行"""
        samples = join((1, "click", 1_500), (1, "click", 1_500), (1, "click", 1_800))
        self.assertEqual(len(samples), 3)
        self.assertEqual(labels(samples, 1), (1, 0, 0))

    def test_7_feedback_without_exposure_is_dropped(self):
        """找不到曝光的反馈不产生样本"""
        samples = join((99, "click", 1_500))
        self.assertEqual(samples["exposure_id"].tolist(), [3, 1, 2])

    def test_8_sample_is_ready_only_when_the_window_ends(self):
        """哪怕反馈早就到了，ready_ms 也是窗口结束的时间"""
        samples = join((1, "click", 1_500))
        self.assertEqual(samples["ready_ms"].tolist(), [8_000, 6_000, 7_000])

    def test_9_a_quiet_period_with_no_feedback_at_all(self):
        """整段时间一条反馈都没有，也要正常产出负样本"""
        samples = join()
        self.assertEqual([labels(samples, i) for i in (1, 2, 3)], [(0, 0, 0)] * 3)


if __name__ == "__main__":
    unittest.main()
