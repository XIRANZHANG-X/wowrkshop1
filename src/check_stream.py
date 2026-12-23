"""核对 Flink 版和 Python 版：同一段日志，样本和窗口计数必须一条不差。

用法（在项目根目录，会先重启流式链路）：
    python -m src.check_stream                 消息最多晚到 20 秒，水位线等 30 秒，应该完全一致
    python -m src.check_stream --delay 120     消息最多晚到 120 秒，超过水位线，看会丢多少
"""
import argparse
import time

import numpy as np
import pandas as pd

from src import stream
from src.features import SlidingWindows
from src.replay import split_streams
from src.run_sql import connect
from src.samples import COLUMNS, LABELS, join_samples

HOURS = 26  # 24 小时窗口至少要装满一次


def load(hours):
    with connect() as con:
        start = pd.read_sql_query("SELECT MIN(time_ms) t FROM events WHERE date = 20220411", con)["t"][0]
        return pd.read_sql_query("SELECT * FROM events WHERE time_ms >= ? AND time_ms < ? AND is_rand = 0", con,
                                 params=(int(start), int(start) + hours * 3_600_000))


def collect(quiet_seconds=15):
    """读到连续 quiet_seconds 秒没有新消息为止。"""
    consumer, rows, last = stream.subscribe("sample", "video_window"), {"sample": [], "video_window": []}, time.time()
    while time.time() - last < quiet_seconds:
        for topic, row in stream.poll(consumer):
            rows[topic].append(row)
            last = time.time()
    consumer.close()
    samples = pd.DataFrame(rows["sample"])
    return samples[samples["exposure_id"] > 0], pd.DataFrame(rows["video_window"])


def compare_windows(samples, flink_windows):
    """逐行核对 Flink 输出的每个窗口，返回 (行数, 不一致的行数, Python 有而 Flink 没有的窗口数)。"""
    windows = SlidingWindows(samples, int(samples["video_id"].max()) + 1)
    wrong = missing = 0
    for size_s, rows in flink_windows.groupby("size_s"):
        mine = windows.lookup(rows["video_id"], rows["end_ms"], size_s * 1000)
        wrong += int(np.any([mine[c] != rows[c].to_numpy() for c in ["exposures", *LABELS]], axis=0).sum())
        # 反方向：Python 里每个非空窗口，Flink 都应该有一行
        slot = samples["ready_ms"] // windows.slide_ms
        pairs = pd.DataFrame({"v": samples["video_id"], "s": slot}).drop_duplicates()
        n = size_s * 1000 // windows.slide_ms
        expected = np.unique(np.concatenate([pairs["v"] * 10 ** 8 + pairs["s"] + 1 + k for k in range(n)]))
        got = rows["video_id"] * 10 ** 8 + rows["end_ms"] // windows.slide_ms
        assert got.is_unique, "同一个窗口输出了两次"
        missing += len(np.setdiff1d(expected, got))
    return len(flink_windows), wrong, missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=int, default=20, help="消息最多晚到多少秒")
    delay = parser.parse_args().delay
    events = load(HOURS)
    exposures, feedbacks = split_streams(events)
    # 故意重复上报 1% 的反馈，结果不应该变
    repeated = pd.concat([feedbacks, feedbacks.sample(frac=0.01, random_state=0)])
    expected = join_samples(exposures, feedbacks, stream.WAIT_MS)

    stream.up()
    started = time.time()
    messages = stream.messages(exposures, repeated, delay * 1000)
    stream.send(messages)
    stream.send(stream.sentinels(messages[-1][0]))
    samples, windows = collect()
    print(f"回放 {HOURS} 小时日志：曝光 {len(exposures):,} 条，反馈 {len(repeated):,} 条，"
          f"最多晚到 {delay} 秒，用时 {time.time() - started:.0f} 秒")

    a = expected.sort_values("exposure_id").reset_index(drop=True)
    b = samples[COLUMNS].sort_values("exposure_id").reset_index(drop=True)
    assert b["exposure_id"].is_unique, "有样本重复"
    both = a.merge(b, on="exposure_id", suffixes=("", "_flink"))
    different = int((both[LABELS].to_numpy() != both[[c + "_flink" for c in LABELS]].to_numpy()).any(axis=1).sum())
    print(f"样本：Python {len(a):,} 条，Flink {len(b):,} 条，少了 {len(a) - len(both):,} 条；标签不同 {different:,} 条")
    print(f"长播正样本：Python {a['long_view'].sum():,}，Flink {b['long_view'].sum():,}")
    total, wrong, missing = compare_windows(samples, windows)
    print(f"窗口（用 Flink 的样本重算）：共 {total:,} 个，计数不同 {wrong:,} 个，缺少 {missing:,} 个")
    same = a.astype("int64").equals(b.astype("int64")) and wrong == 0 and missing == 0
    print("结论：" + ("完全一致" if same else "不一致"))
    return 0 if same or delay > 30 else 1


if __name__ == "__main__":
    raise SystemExit(main())
