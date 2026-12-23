"""把一张"曝光 + 结果"的日志，还原成线上真实的样子：先有曝光，过一会儿才有反馈。"""
import pandas as pd

FEEDBACK_COLUMNS = {"click": "is_click", "long_view": "long_view", "like": "is_like"}


def split_streams(events):
    """拆成 (曝光流, 反馈流)。没发生的反馈不会出现在反馈流里。

    原始日志没有反馈时间。这里假设用户看完离开时，客户端一次性上报全部反馈：
    反馈时间 = 曝光时间 + 观看时长。这是模拟值，面试和展示时要主动说明。
    """
    exposures = events[["exposure_id", "user_id", "video_id", "time_ms"]].rename(columns={"time_ms": "exposure_ms"})
    parts = []
    for name, column in FEEDBACK_COLUMNS.items():
        happened = events[events[column] == 1]
        parts.append(pd.DataFrame({"exposure_id": happened["exposure_id"], "event": name,
                                   "event_ms": happened["time_ms"] + happened["play_time_ms"]}))
    feedbacks = pd.concat(parts).sort_values(["event_ms", "exposure_id"], kind="stable")
    return exposures.reset_index(drop=True), feedbacks.reset_index(drop=True)
