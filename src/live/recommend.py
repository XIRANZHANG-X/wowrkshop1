"""线上推荐：召回 → 排序 → 重排。五种架构只有"排序"这一步不同。"""
import time
from pathlib import Path

import numpy as np
import torch

from src.baselines import ItemCF
from src.dataset import HISTORY, Encoder, load
from src.fusion import fuse
from src.live.pool import build_pool
from src.live.simulator import Habits
from src.recall import MODEL_PATH as TOWER_PATH, TwoTower, item_table
from src.train import CUTOFF, DEVICE, MODEL_DIR, build

ARCHITECTURES = {"hot": "热门榜", "cf": "协同过滤", "deepfm": "DeepFM", "din": "DIN", "mmoe": "MMoE 多目标"}
DEEP = ["deepfm", "din", "mmoe"]
CHANNELS = ("看了又看", "双塔召回", "实时热门", "新内容试探")  # 四路召回
FUSION = (1, 1, 0.3)
RECALL_EACH = 12
TAB = 1
LIVE_DIR = Path("data/models/live")  # 用模拟用户微调过的版本，由 src.live.finetune 生成


class Recommender:
    def __init__(self, finetuned=True):
        folder = LIVE_DIR if finetuned else MODEL_DIR
        events, videos, users = load()
        self.pool = build_pool(events, videos, CUTOFF)
        self.videos = self.pool["video_id"].to_numpy()
        self.position = {int(v): i for i, v in enumerate(self.videos)}
        self.category = self.pool["category"].to_numpy()
        self.base_rate = self.pool["rate"].to_numpy()
        self.habits = Habits.fit(events, videos, CUTOFF)  # 模拟用户的口味和习惯，和模型一样只用 4 月 29 日之前的日志
        past = events[events["date"] < CUTOFF]
        similarity = ItemCF().fit(past, "long_view", len(users), len(videos)).similarity
        self.similarity = np.load(LIVE_DIR / "similarity.npy") if finetuned else similarity[np.ix_(self.videos, self.videos)]
        self.encoder = Encoder(past, videos, users, CUTOFF)
        self.fixed = self.encoder.video_fields(self.videos, self.encoder.last_day)
        vocab = Encoder(events, videos, users, CUTOFF).vocab()
        self.models = {}
        for name in DEEP:
            model = build(name, vocab).to(DEVICE)
            model.load_state_dict(torch.load(folder / f"{name}.pt", map_location=DEVICE))
            self.models[name] = model.eval()
        # 双塔召回：视频向量启动时算好；用户向量每次请求现算，在 CPU 上算一次不到 1 毫秒
        self.tower = TwoTower(vocab)
        self.tower.load_state_dict(torch.load(TOWER_PATH, map_location="cpu"))
        self.tower.eval()
        with torch.no_grad():
            self.item_vectors = self.tower.item_vec({k: torch.as_tensor(v[self.videos]).long() for k, v in item_table(videos).items()})
        # 演示用户的注册天数、关注数不知道，填最常见的值（这两个特征的 0 在双塔训练时从没出现过）
        self.typical = {k: int(users[k].mode()[0]) for k in ("register", "follow")}

    def features(self, history_lists, hour, positions=None):
        """每个用户 × 每个候选一行。演示用户都是新用户：编号填 0，全靠刚刚的行为来认识他。"""
        users = len(history_lists)
        rows = np.tile(np.arange(len(self.videos)), users) if positions is None else np.asarray(positions)
        repeat = len(rows) // users
        n = len(rows)
        history = np.zeros((users, HISTORY), dtype=np.int64)
        for i, h in enumerate(history_lists):
            recent = [v + 1 for v in h[-HISTORY:]]
            if recent:
                history[i, -len(recent):] = recent
        x = {k: v[rows] for k, v in self.fixed.items()}
        x.update(user=np.zeros(n), register=np.zeros(n), follow=np.zeros(n), random=np.zeros(n),
                 user_rate=np.full(n, 12), tab=np.full(n, TAB), hour=np.full(n, hour))
        x.update(self.encoder.history_fields(np.repeat(history, repeat, axis=0)))
        return {k: torch.as_tensor(np.asarray(v), device=DEVICE).long() for k, v in x.items()}

    @torch.no_grad()
    def scores(self, arch, history_lists, hot, hour):
        """返回 (用户数, 48) 的打分。"""
        if arch == "hot":
            return np.tile(hot, (len(history_lists), 1))
        if arch == "cf":
            return np.stack([self.cf(h) for h in history_lists]) + 0.01 * hot
        p = self.models[arch](self.features(history_lists, hour)).cpu().numpy()
        if arch == "mmoe":
            p = fuse(p, FUSION)
        return p.reshape(len(history_lists), -1)

    @torch.no_grad()
    def two_tower(self, history):
        """用 Redis 里最新的长播历史现算用户向量，和 48 个视频向量逐个算内积。演示用户都是新用户，编号填 0。"""
        recent = [v + 1 for v in history[-HISTORY:]]
        h = np.zeros((1, HISTORY), dtype=np.int64)
        if recent:
            h[0, -len(recent):] = recent
        x = {"user": [0], "register": [self.typical["register"]], "follow": [self.typical["follow"]], **self.encoder.history_fields(h)}
        user = self.tower.user_vec({k: torch.as_tensor(np.asarray(v)).long() for k, v in x.items()})
        return (user @ self.item_vectors.T).numpy()[0]

    def cf(self, history):
        recent = [self.position[v] for v in history[-HISTORY:] if v in self.position]
        return self.similarity[recent].sum(axis=0) if recent else np.zeros(len(self.videos))

    def recall(self, history, seen, hot, shown_count, rng):
        """召回：四路各取一些，凑出候选。返回 {视频位置: 最先找到它的那一路}。"""
        blocked = {self.position[v] for v in seen[-20:]}
        free = np.array([i for i in range(len(self.videos)) if i not in blocked])
        channels = {}
        def take(name, score):
            for i in free[np.argsort(-score[free], kind="stable")][:RECALL_EACH]:
                channels.setdefault(int(i), name)
        interest = self.cf(history)
        if interest.any():
            take("看了又看", interest)
        if history:
            take("双塔召回", self.two_tower(history))
        take("实时热门", hot)
        take("新内容试探", -shown_count + rng.random(len(hot)))
        return channels

    def rank(self, arch, channels, history, seen, hot, hour):
        """排序和重排。channels 是召回的结果；换一个 arch，同一批候选就能用另一个模型重排一遍。"""
        candidates = np.array(list(channels))
        score = self.scores(arch, [history], hot, hour)[0]
        ranked = candidates[np.argsort(-score[candidates], kind="stable")]
        # 重排：同一类目最多连着出 2 条
        last = [self.category[self.position[v]] for v in seen[-2:]]
        final = next((i for i in ranked if not (len(last) == 2 and last[0] == last[1] == self.category[i])), ranked[0])
        return {"index": int(final), "moved": bool(final != ranked[0]),
                "ranking": [{"index": int(i), "score": float(score[i]), "channel": channels[int(i)], "chosen": bool(i == final)}
                            for i in ranked[:6]]}

    def recommend(self, arch, history, seen, hot, shown_count, hour, rng):
        """给一个用户选下一条。history：长播过的视频；seen：最近刷到过的；都从旧到新。返回每一步的中间结果。"""
        started = time.perf_counter()
        channels = self.recall(history, seen, hot, shown_count, rng)
        middle = time.perf_counter()
        step = self.rank(arch, channels, history, seen, hot, hour)
        return {**step, "channels": channels, "recall_ms": (middle - started) * 1000, "rank_ms": (time.perf_counter() - middle) * 1000}
