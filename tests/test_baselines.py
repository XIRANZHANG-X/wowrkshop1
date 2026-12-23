import unittest

import numpy as np
import pandas as pd

from src.baselines import ItemCF, popularity_count, popularity_rate, split_by_date

A, B, C, D = 0, 1, 2, 3


def log(*rows):
    """每行：(user_id, video_id, long_view)"""
    return pd.DataFrame(rows, columns=["user_id", "video_id", "long_view"])


class PopularityTest(unittest.TestCase):
    def test_count_only_counts_positives(self):
        train = log((1, A, 1), (2, A, 1), (3, A, 0), (1, B, 0))
        self.assertEqual(popularity_count(train, "long_view", n_videos=3).tolist(), [2, 0, 0])

    def test_rate_shrinks_videos_with_few_exposures_to_the_average(self):
        # A：1 次曝光 1 次长播，看似 100%；B：100 次曝光 60 次长播。B 更可信，应排在前面
        train = log((0, A, 1), *[(u, B, int(u < 60)) for u in range(100)], *[(u, C, 0) for u in range(100)])
        rate = popularity_rate(train, "long_view", n_videos=4, strength=20)
        self.assertGreater(rate[B], rate[A])
        average = train["long_view"].mean()
        self.assertAlmostEqual(rate[A], (1 + 20 * average) / (1 + 20))

    def test_rate_of_a_video_never_shown_is_the_average(self):
        train = log((0, A, 1), (1, A, 0))
        self.assertAlmostEqual(popularity_rate(train, "long_view", n_videos=2, strength=20)[B], 0.5)


class ItemCFTest(unittest.TestCase):
    def setUp(self):
        # 用户 0、1 同时长播了 A 和 B；用户 2 只长播了 A；用户 3 只长播了 C
        self.train = log((0, A, 1), (0, B, 1), (1, A, 1), (1, B, 1), (2, A, 1), (3, C, 1), (2, C, 0))

    def fitted(self):
        return ItemCF().fit(self.train, "long_view", n_users=6, n_videos=4)

    def test_similarity_is_cosine_of_shared_users(self):
        # A 有 3 人长播、B 有 2 人、共同 2 人：2 / sqrt(3 * 2)
        score = self.fitted().score([2], [B])
        self.assertAlmostEqual(score[0], 2 / np.sqrt(3 * 2), places=6)

    def test_watching_the_same_video_twice_counts_once(self):
        self.train = pd.concat([self.train, log((0, A, 1), (0, A, 1))], ignore_index=True)
        self.assertAlmostEqual(self.fitted().score([2], [B])[0], 2 / np.sqrt(3 * 2), places=6)

    def test_recommends_what_similar_users_watched(self):
        to_b, to_c = self.fitted().score([2, 2], [B, C])
        self.assertGreater(to_b, to_c)

    def test_a_video_does_not_recommend_itself(self):
        self.assertAlmostEqual(self.fitted().score([3], [C])[0], 0.0)

    def test_scores_keep_the_order_of_the_request(self):
        model = self.fitted()
        forward = model.score([2, 0, 2], [B, C, C])
        backward = model.score([2, 0, 2][::-1], [B, C, C][::-1])
        np.testing.assert_allclose(forward, backward[::-1])

    def test_user_without_history_falls_back_to_popularity(self):
        to_a, to_b, to_d = self.fitted().score([5, 5, 5], [A, B, D])
        self.assertGreater(to_a, to_b)
        self.assertGreater(to_b, to_d)


class SplitByDateTest(unittest.TestCase):
    def test_everything_from_the_cutoff_on_goes_to_the_test_side(self):
        events = log((0, A, 1), (1, B, 0), (2, C, 1)).assign(date=[20220428, 20220429, 20220430])
        train, test = split_by_date(events, 20220429)
        self.assertEqual(train["date"].tolist(), [20220428])
        self.assertEqual(test["date"].tolist(), [20220429, 20220430])

    def test_changing_the_future_does_not_change_any_score(self):
        events = log((0, A, 1), (0, B, 1), (1, A, 1), (1, B, 1), (2, A, 1), (3, C, 1), (3, D, 1), (2, D, 0))
        events["date"] = [20220420] * 5 + [20220430] * 3
        tampered = events.copy()
        tampered.loc[tampered["date"] >= 20220429, "long_view"] ^= 1

        def scores(data):
            train, _ = split_by_date(data, 20220429)
            return np.concatenate([
                popularity_count(train, "long_view", 4),
                popularity_rate(train, "long_view", 4),
                ItemCF().fit(train, "long_view", 4, 4).score([0, 1, 2, 3], [C, D, B, A]),
            ])

        np.testing.assert_array_equal(scores(events), scores(tampered))


if __name__ == "__main__":
    unittest.main()
