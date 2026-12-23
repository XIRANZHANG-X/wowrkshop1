"""读入快手原始日志，清洗后写进 SQLite。

用法（在项目根目录）：python -m src.load_data
"""
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw/kuairand-pure/KuaiRand-Pure/data")
DB_PATH = Path("data/kuairand.db")
LOG_FILES = [
    "log_standard_4_08_to_4_21_pure.csv",
    "log_standard_4_22_to_5_08_pure.csv",
    "log_random_4_22_to_5_08_pure.csv",
]
BEIJING_OFFSET_MS = 8 * 3600 * 1000


def clean_log(raw):
    """清洗曝光日志，每条曝光只留一行，并按事件时间编号。"""
    # 同一次曝光可能被记进相邻两个小时，用户、视频、毫秒时间戳完全相同就是同一次
    log = raw.drop_duplicates(["user_id", "video_id", "time_ms"])
    log = log.sort_values(["time_ms", "user_id", "video_id"]).reset_index(drop=True)
    # 日志自带的 date、hourmin 有时比真实曝光晚一小时，所以日期一律按 time_ms 重算
    event_time = pd.to_datetime(log["time_ms"] + BEIJING_OFFSET_MS, unit="ms")
    log["date"] = event_time.dt.strftime("%Y%m%d").astype(int)
    log["duration_ms"] = log["duration_ms"].where(log["duration_ms"] > 0)
    log.insert(0, "exposure_id", range(1, len(log) + 1))
    return log.drop(columns="hourmin")


def build_database(raw_dir, db_path):
    """把三份日志和视频基础信息写进一个 SQLite 文件，返回 (清洗前, 清洗后) 的曝光。

    故意不导入 video_features_statistic：它是整月平均值，包含未来信息。
    """
    raw_dir, db_path = Path(raw_dir), Path(db_path)
    raw = pd.concat([pd.read_csv(raw_dir / name) for name in LOG_FILES], ignore_index=True)
    events = clean_log(raw)
    videos = pd.read_csv(raw_dir / "video_features_basic_pure.csv")
    with closing(sqlite3.connect(db_path)) as con, con:
        events.to_sql("events", con, if_exists="replace", index=False)
        videos.to_sql("videos", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX idx_events_date ON events(date)")
    return raw, events


def main():
    raw, events = build_database(RAW_DIR, DB_PATH)
    official = {"正常推荐": (1_436_609, 0), "随机曝光": (1_186_059, 1)}
    for name, (expected, flag) in official.items():
        before, after = (raw["is_rand"] == flag).sum(), (events["is_rand"] == flag).sum()
        print(f"{name}：原始 {before:,} 行（官方 {expected:,}），去重后 {after:,} 行")
        assert before == expected, "行数与官方不一致，检查下载的文件"
    users = raw["user_id"].nunique()
    print(f"用户：{users:,}（官方 27,285）；视频：{raw['video_id'].nunique():,}")
    assert users == 27_285, "用户数与官方不一致，检查下载的文件"
    print(f"已写入 {DB_PATH}")


if __name__ == "__main__":
    main()
