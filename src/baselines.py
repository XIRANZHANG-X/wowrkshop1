"""不用深度学习的基线：两种热门榜和基于物品的协同过滤。"""
import numpy as np
from scipy import sparse


def split_by_date(events, cutoff):
    """站在 cutoff 当天零点：之前的用来训练，当天及以后的用来测试。"""
    past = events["date"] < cutoff
    return events[past], events[~past]


def popularity_count(train, label, n_videos):
    """热门榜（按次数）：每个视频一共拿到多少个正反馈。"""
    return np.bincount(train["video_id"], weights=train[label], minlength=n_videos)


def popularity_rate(train, label, n_videos, strength=20):
    """热门榜（按比率）：正反馈数 / 曝光数。

    曝光太少时比率不可信，所以给每个视频先垫上 strength 次"平均水平"的曝光。
    """
    positives = popularity_count(train, label, n_videos)
    exposures = np.bincount(train["video_id"], minlength=n_videos)
    return (positives + strength * train[label].mean()) / (exposures + strength)


class ItemCF:
    """基于物品的协同过滤：看过的视频和候选视频越像，分越高。"""

    def fit(self, train, label, n_users, n_videos):
        liked = train[train[label] == 1]
        self.history = sparse.csr_matrix(
            (np.ones(len(liked), dtype=np.float32), (liked["user_id"], liked["video_id"])), shape=(n_users, n_videos))
        self.history.data[:] = 1  # 同一用户多次长播同一视频只算一次
        self.popularity = np.asarray(self.history.sum(axis=0)).ravel()

        # 余弦相似度：共同喜欢的人数 / sqrt(各自喜欢的人数之积)
        together = (self.history.T @ self.history).toarray()
        np.fill_diagonal(together, 0)
        norm = np.sqrt(np.maximum(self.popularity, 1))
        self.similarity = together / norm[:, None] / norm[None, :]
        return self

    def score(self, user_ids, video_ids, batch_users=1000):
        """给每一对（用户，视频）打分。没有历史的用户打不出分，退回到热门榜。"""
        user_ids, video_ids = np.asarray(user_ids), np.asarray(video_ids)
        scores = np.empty(len(user_ids))
        order = np.argsort(user_ids, kind="stable")
        for first in range(0, self.history.shape[0], batch_users):
            lo, hi = np.searchsorted(user_ids[order], [first, first + batch_users])
            rows = order[lo:hi]
            if len(rows):
                all_videos = self.history[first:first + batch_users] @ self.similarity
                scores[rows] = all_videos[user_ids[rows] - first, video_ids[rows]]
        no_history = np.diff(self.history.indptr)[user_ids] == 0
        scores[no_history] = self.popularity[video_ids[no_history]]
        return scores
