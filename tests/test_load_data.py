import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.load_data import build_database, clean_log

# 2022-04-22 23:42:10（北京时间）
T0 = 1650642130406


def log_rows(*rows):
    """每行：(user_id, video_id, date, hourmin, time_ms, duration_ms)，其余列填默认值。"""
    df = pd.DataFrame(rows, columns=["user_id", "video_id", "date", "hourmin", "time_ms", "duration_ms"])
    for col in ["is_click", "is_like", "is_follow", "is_comment", "is_forward", "is_hate", "long_view",
                "play_time_ms", "profile_stay_time", "comment_stay_time", "is_profile_enter", "is_rand", "tab"]:
        df[col] = 0
    return df


class CleanLogTest(unittest.TestCase):
    def test_same_exposure_logged_in_two_hours_is_kept_once(self):
        raw = log_rows((27, 728, 20220422, 2300, T0, 51300), (27, 728, 20220423, 0, T0, 51300))
        self.assertEqual(len(clean_log(raw)), 1)

    def test_same_video_shown_again_later_is_a_new_exposure(self):
        raw = log_rows((27, 728, 20220422, 2300, T0, 51300), (27, 728, 20220422, 2300, T0 + 1, 51300))
        self.assertEqual(len(clean_log(raw)), 2)

    def test_date_comes_from_event_time_in_beijing_not_from_the_log(self):
        raw = log_rows((27, 728, 20220423, 0, T0, 51300))
        self.assertEqual(clean_log(raw)["date"].tolist(), [20220422])

    def test_just_after_midnight_in_beijing_belongs_to_the_new_day(self):
        # 北京时间 4 月 23 日 00:12，这时 UTC 还是 4 月 22 日
        raw = log_rows((27, 728, 20220423, 0, T0 + 30 * 60 * 1000, 51300))
        self.assertEqual(clean_log(raw)["date"].tolist(), [20220423])

    def test_zero_duration_means_unknown(self):
        raw = log_rows((1, 1, 20220422, 2300, T0, 0), (1, 2, 20220422, 2300, T0, 9000))
        cleaned = clean_log(raw)
        self.assertEqual(cleaned["duration_ms"].isna().tolist(), [True, False])

    def test_exposure_ids_follow_event_time(self):
        raw = log_rows((1, 1, 20220422, 2300, T0 + 5, 9000), (2, 2, 20220422, 2300, T0, 9000))
        cleaned = clean_log(raw)
        self.assertEqual(cleaned["exposure_id"].tolist(), [1, 2])
        self.assertEqual(cleaned["user_id"].tolist(), [2, 1])


class BuildDatabaseTest(unittest.TestCase):
    def test_writes_events_and_videos_but_not_the_whole_month_statistics(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir, db = Path(tmp), Path(tmp) / "out.db"
            row = (1, 1, 20220422, 2300, T0, 9000)
            log_rows(row).to_csv(raw_dir / "log_standard_4_08_to_4_21_pure.csv", index=False)
            log_rows((1, 2, 20220422, 2300, T0 + 1, 9000)).to_csv(raw_dir / "log_standard_4_22_to_5_08_pure.csv", index=False)
            log_rows((1, 3, 20220422, 2300, T0 + 2, 9000)).to_csv(raw_dir / "log_random_4_22_to_5_08_pure.csv", index=False)
            pd.DataFrame({"video_id": [1, 2, 3], "author_id": [7, 7, 8], "video_type": ["NORMAL"] * 3,
                          "upload_dt": ["2022-04-10"] * 3, "upload_type": ["Web"] * 3, "visible_status": [0] * 3,
                          "video_duration": [9000.0, None, 9000.0], "server_width": [720] * 3, "server_height": [1280] * 3,
                          "music_id": [1] * 3, "music_type": [9] * 3, "tag": [39, 2, 2]}
                         ).to_csv(raw_dir / "video_features_basic_pure.csv", index=False)

            build_database(raw_dir, db)

            with closing(sqlite3.connect(db)) as con:
                tables = {name for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
                self.assertEqual(tables, {"events", "videos"})
                self.assertEqual(con.execute("SELECT COUNT(*) FROM events").fetchone()[0], 3)
                self.assertEqual(con.execute("SELECT COUNT(*) FROM videos").fetchone()[0], 3)


if __name__ == "__main__":
    unittest.main()
