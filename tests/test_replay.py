import unittest

import pandas as pd

from src.replay import split_streams


def events():
    return pd.DataFrame({
        "exposure_id": [1, 2, 3],
        "user_id": [10, 10, 11],
        "video_id": [100, 101, 100],
        "time_ms": [1_000, 2_000, 3_000],
        "play_time_ms": [60_000, 0, 5_000],
        "is_click": [1, 0, 1],
        "long_view": [1, 0, 0],
        "is_like": [0, 0, 1],
    })


class SplitStreamsTest(unittest.TestCase):
    def test_exposure_stream_has_one_row_per_exposure_and_no_outcome(self):
        exposures, _ = split_streams(events())
        self.assertEqual(list(exposures.columns), ["exposure_id", "user_id", "video_id", "exposure_ms"])
        self.assertEqual(exposures["exposure_id"].tolist(), [1, 2, 3])
        self.assertEqual(exposures["exposure_ms"].tolist(), [1_000, 2_000, 3_000])

    def test_feedback_stream_only_contains_what_happened(self):
        _, feedbacks = split_streams(events())
        happened = set(zip(feedbacks["exposure_id"], feedbacks["event"]))
        self.assertEqual(happened, {(1, "click"), (1, "long_view"), (3, "click"), (3, "like")})

    def test_feedback_arrives_when_the_user_stops_watching(self):
        _, feedbacks = split_streams(events())
        arrival = dict(zip(feedbacks["exposure_id"], feedbacks["event_ms"]))
        self.assertEqual(arrival, {1: 61_000, 3: 8_000})

    def test_feedback_stream_is_ordered_by_arrival(self):
        _, feedbacks = split_streams(events())
        self.assertEqual(feedbacks["event_ms"].tolist(), [8_000, 8_000, 61_000, 61_000])


if __name__ == "__main__":
    unittest.main()
