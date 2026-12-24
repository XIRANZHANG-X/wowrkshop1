"""演示系统的规则：反馈怎么算、融合怎么排、服务器怎么拒绝坏请求、SQL 模板填得对不对。"""
import threading
import unittest
from collections import deque

import numpy as np

from src import stream
from src.fusion import fuse
from src.live.engine import PLAY_SPEED, Engine
from src.live.finetune import top_choice_value
from src.live.pool import MAX_SECONDS
import pandas as pd

from src.live.pool import CATEGORIES
from src.live.recommend import CHANNELS, Recommender
from src.live.simulator import MAX_VIEWS, PATIENCE, Habits, SimulatedUser, feedback_events


class RulesTest(unittest.TestCase):
    def test_feedback_thresholds(self):
        self.assertEqual(feedback_events(6.9, False), [])
        self.assertEqual(feedback_events(7, False), ["click"])
        self.assertEqual(feedback_events(18, True), ["click", "long_view", "like"])

    def test_simulated_user_follows_own_taste_and_video_quality(self):
        habits = Habits.simple()
        user = SimulatedUser(1, np.random.default_rng(0), ["美食"], habits)
        average = habits.category_rate["美食"]  # 和类目平均一样好的视频
        def rate(category, video_rate):
            return np.mean([user.watch(category, video_rate, 60)[0] >= 18 for _ in range(3000)])
        self.assertAlmostEqual(rate("美食", average), user.taste["美食"], delta=0.03)
        self.assertAlmostEqual(rate("运动", habits.category_rate["运动"]), user.taste["运动"], delta=0.02)
        self.assertGreater(rate("美食", 0.3), rate("美食", average) + 0.05)  # 好视频更容易被看完

    def test_top_choice_is_picked_among_unwatched_videos(self):
        """第 0 个视频分最高但已经看过：挑的是剩下里分最高的第 2 个，它的真实长播概率是 0.4。"""
        value = top_choice_value(np.array([[0.9, 0.1, 0.5]]), np.array([[0.2, 0.8, 0.4]]), np.array([[False, True, True]]))
        self.assertAlmostEqual(value, 0.4)

    def test_fusion_multiplies_and_ignores_zero_weight(self):
        p = np.array([[0.5, 0.2, 0.01], [0.5, 0.1, 0.05]])
        np.testing.assert_allclose(fuse(p, (1, 1, 0)), [0.1, 0.05])
        self.assertGreater(*fuse(p, (0, 0, 1))[::-1])


class HabitsTest(unittest.TestCase):
    """口味从随机曝光里估计：造一份日志，每人偏爱一个类目，看估计出来的对不对。"""

    def setUp(self):
        rng = np.random.default_rng(0)
        tags = list(CATEGORIES)
        self.videos = pd.DataFrame({"tag_raw": np.repeat(tags, 5), "duration_ms": 60_000})
        rows = []
        for user in range(40):
            favourite = user % len(tags)
            for _ in range(120):
                video = int(rng.integers(len(self.videos)))
                liked = tags.index(self.videos["tag_raw"][video]) == favourite
                long_view = int(rng.random() < (0.5 if liked else 0.05))
                rows.append((user, video, 1, 20220420, long_view, 30_000 if long_view else 2_000, int(long_view and rng.random() < 0.1)))
        rows.append((99, 0, 1, 20220420, 1, 30_000, 0))  # 只有一次曝光的用户，不够格当模拟用户
        self.events = pd.DataFrame(rows, columns=["user_id", "video_id", "is_rand", "date", "long_view", "play_time_ms", "is_like"])

    def test_each_simulated_taste_comes_from_one_real_user(self):
        habits = Habits.fit(self.events, self.videos, before=20220429)
        self.assertEqual(habits.tastes.shape, (40, len(CATEGORIES)))
        names = list(CATEGORIES.values())
        for user in range(40):
            self.assertEqual(habits.favourite[user], names[user % len(names)])

    def test_persona_picks_a_user_who_loves_that_category(self):
        habits = Habits.fit(self.events, self.videos, before=20220429)
        for name in CATEGORIES.values():
            user = SimulatedUser(1, np.random.default_rng(0), [name], habits)
            self.assertEqual(user.interests, [name])

    def test_someone_below_average_everywhere_has_no_favourite(self):
        """哪类都不比平均用户爱看的人，没有最爱；不能因为某一类"差得最少"就算他最爱这一类。"""
        tastes = [[0.05] * 8, [0.1] * 2 + [0.4] + [0.1] * 5]
        habits = Habits(Habits.simple().category_rate, tastes, np.full((2, 8), 30.0), np.linspace(1, 6, 101), np.linspace(0.2, 1.2, 101), 0.02)
        self.assertEqual(habits.favourite, [None, "美食"])

    def test_persona_tastes_keep_that_category_on_top(self):
        """手机上选"爱看美食"：口味按不确定性抽，但抽出来的也得是美食比平均高得最多，不然观众看到的人设就不对。"""
        tastes = [[0.1] * 2 + [0.2] + [0.1] * 5]
        habits = Habits(Habits.simple().category_rate, tastes, np.full((1, 8), 5.0), np.linspace(1, 6, 101), np.linspace(0.2, 1.2, 101), 0.02)
        rng = np.random.default_rng(0)
        for _ in range(200):
            taste, favourite = habits.sample(rng, "美食")
            self.assertEqual(favourite, "美食")
            self.assertEqual(habits.top(list(taste.values())), "美食")

    def test_tastes_are_drawn_with_each_users_uncertainty(self):
        """只看过十几次的类目，口味要按不确定性抽一个，不能直接取平均：平均值会把人和人的差别压小一半。"""
        one = Habits(Habits.simple().category_rate, [[0.3] * 8], [[20] * 8], np.linspace(1, 6, 101), np.linspace(0.2, 1.2, 101), 0.02)
        draws = np.array([one.sample(np.random.default_rng(i))[0]["美食"] for i in range(3000)])
        self.assertAlmostEqual(draws.mean(), 0.3, delta=0.01)
        self.assertAlmostEqual(draws.std(), np.sqrt(0.3 * 0.7 / 21), delta=0.01)  # Beta(6, 14) 的标准差

    def test_prior_strength_is_fitted_per_category(self):
        habits = Habits.fit(self.events, self.videos, before=20220429)
        self.assertEqual(habits.strength.shape, habits.tastes.shape)
        self.assertTrue(np.all(habits.strength > 0))

    def test_videos_without_a_duration_are_skipped(self):
        """真实数据里有的视频没有时长：一个 NaN 就会让分位数全变成 NaN，模拟用户看出 NaN 秒。"""
        self.videos.loc[0, "duration_ms"] = np.nan
        habits = Habits.fit(self.events, self.videos, before=20220429)
        self.assertTrue(np.all(np.isfinite(habits.completion)) and np.all(np.isfinite(habits.skip_seconds)))
        user = SimulatedUser(1, np.random.default_rng(0), ["美食"], habits)
        self.assertTrue(all(np.isfinite(user.watch("美食", 0.9, 60)[0]) for _ in range(200)))

    def test_watch_habits_come_from_the_log(self):
        habits = Habits.fit(self.events, self.videos, before=20220429)
        self.assertAlmostEqual(np.median(habits.skip_seconds), 2.0)
        self.assertAlmostEqual(np.median(habits.completion), 0.5)
        self.assertTrue(0.05 < habits.like_rate < 0.15)


class LeaveTest(unittest.TestCase):
    def user(self):
        return SimulatedUser(1, np.random.default_rng(0), ["美食"])

    def test_leaves_after_patience_misses_in_a_row(self):
        user = self.user()
        for seconds in [3] * (PATIENCE - 1) + [30] + [2] * (PATIENCE - 1):  # 中间长播了一条，前面的不算连续
            user.record(seconds)
        self.assertFalse(user.leaving)
        user.record(1)
        self.assertTrue(user.leaving)

    def test_leaves_after_max_views(self):
        user = self.user()
        for _ in range(MAX_VIEWS - 1):
            user.record(30)
        self.assertFalse(user.leaving)
        user.record(30)
        self.assertTrue(user.leaving)

    def test_keeps_the_same_totals_as_the_feedback(self):
        """自己记下的次数和毫秒数，要和发给 Kafka 的完全一样，才能拿来核对 Flink 的会话窗口。"""
        user = self.user()
        for seconds in (18.0006, 3.5, 40):
            user.record(seconds)
        self.assertEqual((user.views, user.long_views, user.play_ms), (3, 2, 18000 + 3500 + 40000))

    def test_watch_records_each_view(self):
        user = self.user()
        play, _ = user.watch("美食", 1, 60)
        self.assertEqual((user.views, user.misses), (1, 0 if play >= 18 else 1))


class DuplicateTest(unittest.TestCase):
    def test_replayed_message_is_saved_once(self):
        """Flink 重启后会重发消息，同一次长播只能进兴趣列表一次。"""
        class FakeRedis(dict):
            def set(self, key, value, nx, ex):
                return None if key in self else self.update({key: value}) or True

            def pipeline(self):
                return self

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def rpush(self, key, value):
                self.setdefault(key, []).append(value)

            def ltrim(self, *_):
                pass

            expire = ltrim

            def execute(self):
                pass

        engine = Engine.__new__(Engine)
        engine.redis = FakeRedis()
        row = {"user_id": 1, "video_id": 9, "exposure_id": 5, "event": "long_view"}
        engine.save_action(row)
        engine.save_action(row)
        self.assertEqual(engine.redis["user:1:history"], [9])


class RankAgainTest(unittest.TestCase):
    """召回、排序、重排分得开：看板上换一个模型，要能拿同一批候选重排一遍。用一个只有 6 个视频的假推荐器。"""

    def setUp(self):
        r = self.r = Recommender.__new__(Recommender)
        r.videos = np.arange(100, 106)
        r.position = {int(v): i for i, v in enumerate(r.videos)}
        r.category = np.array(["美食", "美食", "美食", "运动", "运动", "游戏"])
        r.cf = lambda history: np.array([0, 3, 2, 0, 0, 0.0]) * bool(history)  # 没有历史就全是 0，和真的一样
        r.two_tower = lambda history: np.array([0, 9, 0, 8, 0, 0.0])
        scores = {"din": [.1, .9, .8, .3, .2, .0], "hot": [.0, .1, .2, .3, .8, .9]}
        r.scores = lambda arch, histories, hot, hour: np.array([scores[arch]])

    def test_candidate_is_credited_to_the_first_channel_that_found_it(self):
        channels = self.r.recall([104], [], np.zeros(6), np.zeros(6), np.random.default_rng(0))
        self.assertEqual(set(channels), set(range(6)))
        self.assertEqual(channels[1], "看了又看")
        self.assertTrue(set(channels.values()) <= set(CHANNELS))

    def test_new_user_has_only_hot_and_new_videos(self):
        channels = self.r.recall([], [], np.zeros(6), np.zeros(6), np.random.default_rng(0))
        self.assertTrue(set(channels.values()) <= {"实时热门", "新内容试探"})

    def test_same_candidates_ranked_by_another_model(self):
        channels = {1: "看了又看", 3: "双塔召回", 5: "实时热门"}
        din, hot = (self.r.rank(arch, channels, [], [], None, 12) for arch in ("din", "hot"))
        self.assertEqual([x["index"] for x in din["ranking"]], [1, 3, 5])
        self.assertEqual([x["index"] for x in hot["ranking"]], [5, 3, 1])
        self.assertEqual([x["channel"] for x in hot["ranking"]], ["实时热门", "双塔召回", "看了又看"])
        self.assertEqual((din["index"], hot["index"]), (1, 5))

    def test_third_video_of_one_category_in_a_row_is_skipped(self):
        channels = {1: "看了又看", 2: "看了又看", 3: "双塔召回"}
        step = self.r.rank("din", channels, [], [100, 101], None, 12)
        self.assertEqual((step["index"], step["moved"]), (3, True))
        self.assertFalse(self.r.rank("din", channels, [], [103, 101], None, 12)["moved"])


class DashboardTest(unittest.TestCase):
    """看板"在线学习"那一页画的东西：等反馈的曝光、攒着的一批样本、每台手机正在放什么。"""

    def setUp(self):
        e = self.engine = Engine.__new__(Engine)
        e.lock = threading.RLock()
        e.undecided, e.waiting, e.pending, e.samples, e.to_learn = {}, {}, {}, deque(), []
        e.delays = {"action": deque(), "sample": deque()}
        e.save_action = lambda row: None

    def action(self, exposure_id, event):
        self.engine.on_action({"exposure_id": exposure_id, "user_id": 1, "video_id": 9, "event": event, "event_ms": 0})

    def test_exposure_waits_for_its_label_until_the_sample_arrives(self):
        e = self.engine
        e.undecided = {7: [1000, 0], 8: [2000, 0]}
        self.action(7, "click")
        self.assertEqual([x[2] for x in e.undecided_list(now=5000)], [0, 0])  # 有效播放还不是长播
        self.action(7, "long_view")
        self.action(99, "long_view")  # 上一次运行留下的曝光，不认识就跳过
        self.assertEqual(e.undecided_list(now=5000), [[7, 4000, 1], [8, 3000, 0]])
        e.on_sample({"exposure_id": 7, "exposure_ms": 1000, "click": 1, "long_view": 1, "like": 0})
        self.assertEqual([x[0] for x in e.undecided_list(now=5000)], [8])

    def test_exposures_stuck_for_too_long_are_dropped(self):
        """Flink 停掉以后样本出不来，曝光会越堆越多，太老的就不画了。"""
        e = self.engine
        e.undecided = {1: [0, 0], 2: [100_000, 0]}
        e.drop_stuck(now=120_000)
        self.assertEqual(list(e.undecided), [2])

    def test_batch_counts_samples_and_long_views(self):
        e = self.engine
        for i, long_view in enumerate((1, 0, 0)):
            e.pending[i] = ("din", 0, [], 12, True)
            e.on_sample({"exposure_id": i, "exposure_ms": 0, "click": 1, "long_view": long_view, "like": 0})
        self.assertEqual(e.batch(), {"n": 3, "long_view": 1})


class PipelineTest(unittest.TestCase):
    def test_every_placeholder_is_filled(self):
        for config in (stream.LOG, stream.LIVE):
            stream.render(config)
            text = stream.RENDERED.read_text(encoding="utf-8")
            self.assertNotIn("{", text)
            self.assertIn(f"exposure_ms + {config['wait_s']} * 1000", text)
            self.assertIn(f"'execution.buffer-timeout.interval' = '{config['buffer_ms']} ms'", text)

    def test_live_waits_longer_than_the_longest_watch(self):
        """模拟用户 5 倍速看完最长的视频要 30 秒。等得比这短，长播会被当成负样本，一个会话也会被切成两段。"""
        longest = MAX_SECONDS / PLAY_SPEED + 1
        self.assertGreater(stream.LIVE["wait_s"], longest)
        self.assertGreater(stream.LIVE["session_gap_s"], longest)


if __name__ == "__main__":
    unittest.main()
