"""把曝光流和反馈流拼成训练样本（pandas 版）。流式版见 stream/pipeline.sql，两版结果必须一致。"""

LABELS = ["click", "long_view", "like"]
COLUMNS = ["exposure_id", "user_id", "video_id", "exposure_ms", *LABELS, "ready_ms"]


def join_samples(exposures, feedbacks, window_ms):
    """每条曝光等 window_ms 毫秒，期间等到什么反馈，就把对应标签记为 1。规则见 exercises/ex1_samples.py。"""
    samples = exposures.copy()
    samples["ready_ms"] = samples["exposure_ms"] + window_ms
    # 内连接顺便丢掉了找不到曝光的反馈；这里只筛反馈，不动曝光，所以负样本不会丢
    arrived = feedbacks.merge(samples[["exposure_id", "ready_ms"]], on="exposure_id")
    in_time = arrived[arrived["event_ms"] <= arrived["ready_ms"]]
    for label in LABELS:
        # isin 只问"有没有"，重复上报也不会多出行
        happened = in_time.loc[in_time["event"] == label, "exposure_id"]
        samples[label] = samples["exposure_id"].isin(happened).astype(int)
    return samples[COLUMNS]
