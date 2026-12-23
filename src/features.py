"""特征。每个函数都只用"那一刻查得到"的信息，防止特征穿越。"""
import numpy as np

MINUTE_MS = 60_000
SLIDE_MS = 10 * MINUTE_MS
WINDOW_COLUMNS = ["exposures", "click", "long_view", "like"]


class SlidingWindows:
    """每个视频在滑动窗口里的曝光数和反馈数，每 slide_ms 更新一次。

    计入窗口的时间是样本的 ready_ms（标签定下来的时间），不是曝光时间：
    12:04 的曝光要等到 12:09 才知道有没有长播，12:05 查特征时不能用它。
    """

    def __init__(self, samples, n_videos, slide_ms=SLIDE_MS):
        self.slide_ms = slide_ms
        slot = samples["ready_ms"].to_numpy() // slide_ms
        self.first = int(slot.min())
        n_slots = int(slot.max()) - self.first + 1
        cell = samples["video_id"].to_numpy() * n_slots + slot - self.first
        self.cumulative = {}
        for name in WINDOW_COLUMNS:
            weights = None if name == "exposures" else samples[name].to_numpy()
            counts = np.bincount(cell, weights=weights, minlength=n_videos * n_slots).reshape(n_videos, n_slots)
            # 第 i 列 = 前 i 个时间片的累计，任意窗口都等于两个累计值相减
            self.cumulative[name] = np.pad(np.cumsum(counts, axis=1, dtype=np.int32), ((0, 0), (1, 0)))

    def lookup(self, video_ids, at_ms, size_ms):
        """在 at_ms 这一刻，能查到的最近一个已结束窗口 [end - size, end) 的计数。"""
        end = np.asarray(at_ms) // self.slide_ms - self.first
        last = self.cumulative["exposures"].shape[1] - 1
        start = np.clip(end - size_ms // self.slide_ms, 0, last)
        end = np.clip(end, 0, last)
        video_ids = np.asarray(video_ids)
        return {name: c[video_ids, end] - c[video_ids, start] for name, c in self.cumulative.items()}


def smoothed_rate(positives, exposures, prior, strength=20):
    """正反馈率。曝光太少时比率不可信，先垫上 strength 次平均水平的曝光。"""
    return (positives + strength * prior) / (exposures + strength)


def recent_history(user_ids, at_ms, liked, length=20):
    """每一行：该用户在 at_ms 之前（不含）最近 length 个长播视频，最近的在最后，不足的在左边补 0。

    liked 要有 user_id, video_id, event_ms 三列。返回的视频编号整体加 1，0 留给补位。
    """
    liked = liked.sort_values(["user_id", "event_ms"], kind="stable")
    videos = np.concatenate([[0], liked["video_id"].to_numpy() + 1])
    owner = np.concatenate([[-1], liked["user_id"].to_numpy()])
    # 把（用户，时间）合成一个可排序的整数，一次二分就能找到每行的截止位置
    base = int(min(liked["event_ms"].min(), np.min(at_ms)))
    span = int(max(liked["event_ms"].max(), np.max(at_ms))) - base + 1
    keys = liked["user_id"].to_numpy() * span + liked["event_ms"].to_numpy() - base
    user_ids = np.asarray(user_ids)
    end = np.searchsorted(keys, user_ids * span + np.asarray(at_ms) - base, side="left")
    position = np.maximum(end[:, None] - np.arange(length - 1, -1, -1), 0)
    return np.where(owner[position] == user_ids[:, None], videos[position], 0).astype(np.int32)
