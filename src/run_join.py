"""用你写的 join_samples 拼真实日志，比较不同等待窗口。用法（在项目根目录）：python -m src.run_join

只取 4 月 12 日一天的正常推荐日志。反馈时间是模拟的，见 src/replay.py。
"""
import pandas as pd

from src.replay import split_streams
from src.run_sql import connect
from src.samples import join_samples

WINDOWS_SECONDS = [30, 60, 120, 300, 600]
DURATION_GROUPS = {"≤30秒": (0, 30), "30–60秒": (30, 60), "1–2分钟": (60, 120), "2–5分钟": (120, 300), ">5分钟": (300, 1e9)}


def kept_share(events, samples):
    """真实发生的长播，有多大比例在样本里被记成了正样本：先看全部，再按视频时长分组。"""
    real = events[events["long_view"] == 1]
    caught = real["exposure_id"].isin(samples.loc[samples["long_view"] == 1, "exposure_id"])
    seconds = real["duration_ms"].astype(float) / 1000
    result = {"全部": caught.mean()}
    for name, (low, high) in DURATION_GROUPS.items():
        result[name] = caught[(seconds > low) & (seconds <= high)].mean()
    return result


def main():
    with connect() as con:
        events = pd.read_sql_query("SELECT * FROM events WHERE is_rand = 0 AND date = 20220412", con)
    exposures, feedbacks = split_streams(events)
    print(f"曝光 {len(exposures):,} 条，反馈 {len(feedbacks):,} 条，其中长播 {events['long_view'].sum():,} 条")
    print("下表：真实长播中，被样本记成正样本的比例")
    rows = []
    for seconds in WINDOWS_SECONDS:
        samples = join_samples(exposures, feedbacks, seconds * 1000)
        assert len(samples) == len(exposures), "样本数应与曝光数相同"
        rows.append({"等待秒数": seconds, **{k: f"{v:.1%}" for k, v in kept_share(events, samples).items()}})
    pd.set_option("display.unicode.east_asian_width", True, "display.width", 160)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
