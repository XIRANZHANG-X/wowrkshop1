"""召回：从 7,583 个视频里先挑出几百个交给排序。比较双塔模型和现在的三条规则。

用法：python -m src.recall      结果写入 docs/results/recall.json，模型存到 data/models/two_tower.pt

双塔：用户塔和视频塔各把输入变成一个 64 维的单位向量，内积越大，越可能长播。
- 视频塔只用视频自己的信息（编号、类目、作者、时长），向量可以提前算好、建索引；
- 用户塔用用户编号和最近 20 个长播视频，每次请求现算：历史一更新，召回马上跟着变，模型不用重训。
训练用批内负样本：一批里别人的正样本，就当我的负样本，不用另外采负样本。

评估：4 月 29 日之后的每一次长播，用那一刻之前的信息给这个用户召回前 K 个，看里面有没有它。
- 主要看随机曝光里的长播：随机曝光几乎均匀地覆盖了所有视频，没被谁挑过。
  正常曝光是旧系统挑出来的，热门视频本来就被推得多，按它来算会偏向热门。
- 每个用户先算自己的召回率，再对用户平均；按用户重抽样给 95% 区间。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.baselines import ItemCF
from src.dataset import HISTORY, base_vocab, load
from src.features import recent_history
from src.freshness import HOUR_MS, day_start_ms
from src.metrics import user_bootstrap
from src.train import CUTOFF, DEVICE, MODEL_DIR, VALID_FROM

KS = (50, 100, 200, 500)
MAIN_K = 200
TEMPERATURES = (0.05, 0.1, 0.2)
MAX_EPOCHS = 10
SEEDS = (0, 1, 2)
REPS = 1000
RESULT = Path("docs/results/recall.json")
MODEL_PATH = MODEL_DIR / "two_tower.pt"
ITEM_FIELDS = ("video", "tag", "author", "duration", "upload_type")


class TwoTower(torch.nn.Module):
    def __init__(self, vocab, dim=32, out=64):
        super().__init__()
        emb = torch.nn.Embedding
        self.user = emb(vocab["user"], dim)  # 0 是"不认识的用户"：训练时随机抹掉编号，新用户也能用
        self.register, self.follow = emb(vocab["register"], 8), emb(vocab["follow"], 8)
        self.video = emb(vocab["video"], dim, padding_idx=0)  # 历史和视频塔共用；0 是历史的补位
        self.tag = emb(vocab["tag"], 16, padding_idx=0)
        self.author = emb(vocab["author"], dim)
        self.duration, self.upload_type = emb(vocab["duration"], 8), emb(vocab["upload_type"], 8)

        def mlp(width):
            return torch.nn.Sequential(torch.nn.Linear(width, 128), torch.nn.ReLU(), torch.nn.Linear(128, out))
        self.user_mlp, self.item_mlp = mlp(dim + 8 + 8 + dim + 16), mlp(dim + 16 + dim + 8 + 8)

    def user_vec(self, x):
        """历史取平均：和顺序、补位都无关。"""
        mask = (x["hist_video"] > 0).unsqueeze(-1).float()
        count = mask.sum(dim=1).clamp(min=1)
        videos = (self.video(x["hist_video"]) * mask).sum(dim=1) / count
        tags = (self.tag(x["hist_tag"]) * mask).sum(dim=1) / count
        z = torch.cat([self.user(x["user"]), self.register(x["register"]), self.follow(x["follow"]), videos, tags], dim=1)
        return F.normalize(self.user_mlp(z), dim=1)

    def item_vec(self, x):
        z = torch.cat([self.video(x["video"]), self.tag(x["tag"]), self.author(x["author"]),
                       self.duration(x["duration"]), self.upload_type(x["upload_type"])], dim=1)
        return F.normalize(self.item_mlp(z), dim=1)


def in_batch_loss(user_vec, item_vec, user_ids, video_ids, log_q=None, temperature=0.05):
    """一批里第 i 个用户的正样本是第 i 个视频，其余视频都当他的负样本。返回平均交叉熵。

    - log_q：这一批每个视频被抽进来的概率取对数（约等于它在训练正样本里的占比）。热门视频常被别人带进批里，
      在我这里就常当负样本；不扣掉的话，模型会把热门视频压得过低（logQ 纠偏，Yi 等 2019）。
    - 同一个视频、或同一个人在一批里出现两次时，那一列不是负样本，要遮掉。
    """
    logits = user_vec @ item_vec.T / temperature
    if log_q is not None:
        logits = logits - log_q[None, :]
    same = (video_ids[:, None] == video_ids[None, :]) | (user_ids[:, None] == user_ids[None, :])
    same.fill_diagonal_(False)
    logits = logits.masked_fill(same, float("-inf"))
    return F.cross_entropy(logits, torch.arange(len(logits), device=logits.device))


def ranked(scores, exclude, k_max):
    """去掉历史后的前 k_max 个视频，以及每个视频在其中排第几（不在里面、或在历史里，都记 k_max）。

    scores：(行数, 视频数)；exclude：每行的历史（编号 + 1，0 是补位）。
    """
    scores = scores.float().clone()
    keep = exclude > 0
    rows = torch.arange(len(scores), device=scores.device)[:, None].expand_as(exclude)
    scores[rows[keep], exclude[keep].long() - 1] = float("-inf")
    k = min(k_max, scores.shape[1])
    top = scores.topk(k, dim=1).indices
    position = torch.full(scores.shape, k_max, dtype=torch.long, device=scores.device)
    position.scatter_(1, top, torch.arange(k, device=scores.device).expand(len(top), -1))
    position[rows[keep], exclude[keep].long() - 1] = k_max
    return top, position


def rank_of(scores, positives, exclude, k_max=max(KS)):
    """去掉历史后，正样本排第几（从 0 数）；不在前 k_max 个里就记 k_max。"""
    _, position = ranked(scores, exclude, k_max)
    return position[torch.arange(len(positives), device=positives.device), positives].cpu().numpy()


def interleaved_rank(scores_a, scores_b, positives, exclude, k_max=max(KS)):
    """两路召回轮流各取一个（a 先）、去掉重复，合成一个列表。返回正样本在合并列表里排第几；排不进前 k_max 就记 k_max。

    a 的第 i 名在合并列表里的轮次是 2i，b 的第 j 名是 2j + 1，一个视频取两路里较早的轮次。
    排在正样本前面的，就是 a 的前 na 名和 b 的前 nb 名合起来、去掉重复后的个数。
    """
    top_a, pos_a = ranked(scores_a, exclude, k_max)
    _, pos_b = ranked(scores_b, exclude, k_max)
    rows = torch.arange(len(positives), device=positives.device)
    ra, rb = pos_a[rows, positives], pos_b[rows, positives]
    turn = torch.minimum(2 * ra, 2 * rb + 1)
    na, nb = (turn + 1) // 2, turn // 2
    in_prefix = torch.arange(top_a.shape[1], device=top_a.device)[None, :] < na[:, None]
    overlap = (in_prefix & (pos_b.gather(1, top_a) < nb[:, None])).sum(dim=1)
    position = na + nb - overlap
    found = ((ra < k_max) | (rb < k_max)) & (position < k_max)
    return torch.where(found, position, torch.full_like(position, k_max)).cpu().numpy()


def hits_at(scores, positives, exclude, ks=KS):
    """(行数, len(ks)) 的布尔数组：去掉历史后的前 k 个里有没有正样本。"""
    rank = rank_of(scores, positives, exclude, max(ks))
    return np.stack([rank < k for k in ks], axis=1)


def per_user(user_ids, hits):
    """每个用户的召回率 = 他的长播里被召回的比例。返回 (用户编号, (用户数, 列数))，按编号排好。"""
    ids, inverse = np.unique(user_ids, return_inverse=True)
    total = np.zeros((len(ids), hits.shape[1]))
    np.add.at(total, inverse, hits)
    return ids, total / np.bincount(inverse)[:, None]


def liked_table(events):
    """所有长播，以及答案揭晓的时刻（曝光时间 + 观看时长）。"""
    lv = events[events["long_view"] == 1]
    return pd.DataFrame({"user_id": lv["user_id"], "video_id": lv["video_id"], "event_ms": lv["time_ms"] + lv["play_time_ms"]})


def item_table(videos):
    """所有视频的视频塔输入，第 i 行就是视频 i。"""
    return {"video": np.arange(len(videos)) + 1, **{k: videos[k].to_numpy() for k in ITEM_FIELDS[1:]}}


def user_inputs(user_ids, at_ms, users, videos, liked):
    """每行一个用户在 at_ms 那一刻的用户塔输入。历史只含 at_ms 之前已经揭晓的长播。"""
    history = recent_history(user_ids, at_ms, liked, HISTORY)
    tags = np.concatenate([[0], videos["tag"].to_numpy()])
    return {"user": user_ids + 1, "register": users["register"].to_numpy()[user_ids],
            "follow": users["follow"].to_numpy()[user_ids], "hist_video": history, "hist_tag": tags[history]}


def train(model, x_user, user_ids, video_ids, items, log_q, temperature, epochs, batch=2048, id_dropout=0.2, after_epoch=None):
    """x_user：每个训练正样本的用户塔输入；video_ids：对应的正样本；items：所有视频的视频塔输入。都已在 GPU 上。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(epochs):
        order = torch.randperm(len(video_ids), device=video_ids.device)
        for start in range(0, len(order), batch):
            rows = order[start:start + batch]
            xu = {k: v[rows].long() for k, v in x_user.items()}
            if id_dropout:
                xu["user"] = xu["user"].masked_fill(torch.rand(len(rows), device=rows.device) < id_dropout, 0)
            v = video_ids[rows]
            loss = in_batch_loss(model.user_vec(xu), model.item_vec({k: t[v] for k, t in items.items()}),
                                 user_ids[rows], v, None if log_q is None else log_q[v], temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if after_epoch:
            after_epoch(epoch + 1)


@torch.no_grad()
def ranks(score, positives, exclude, batch=2048):
    """score(lo, hi) 返回第 lo 到 hi 行对所有视频的打分。"""
    return np.concatenate([rank_of(score(lo, min(lo + batch, len(positives))), positives[lo:lo + batch], exclude[lo:lo + batch])
                           for lo in range(0, len(positives), batch)])


@torch.no_grad()
def merged_ranks(score_a, score_b, positives, exclude, batch=1024):
    """两路轮流合并后的名次，score_a、score_b 的用法同 ranks。"""
    return np.concatenate([interleaved_rank(score_a(lo, min(lo + batch, len(positives))), score_b(lo, min(lo + batch, len(positives))),
                                            positives[lo:lo + batch], exclude[lo:lo + batch])
                           for lo in range(0, len(positives), batch)])


def recall_table(user_ids, rank, ks=KS):
    """把每次长播的名次变成每个用户在各个 K 下的召回率。"""
    return per_user(user_ids, np.stack([rank < k for k in ks], axis=1))


def main():
    events, videos, users = load()
    n_videos, cut_ms, valid_ms = len(videos), day_start_ms(CUTOFF), day_start_ms(VALID_FROM)
    liked = liked_table(events)
    vocab = base_vocab(videos, users)
    items = {k: torch.as_tensor(v, device=DEVICE).long() for k, v in item_table(videos).items()}
    lv = events[events["long_view"] == 1]
    known = (lv["time_ms"] + lv["play_time_ms"]).to_numpy()

    def inputs(rows, at_ms):
        x = user_inputs(rows["user_id"].to_numpy(), np.broadcast_to(at_ms, len(rows)), users, videos, liked)
        return {k: torch.as_tensor(np.asarray(v, dtype=np.int32), device=DEVICE) for k, v in x.items()}

    def positives(rows):
        return torch.as_tensor(rows["video_id"].to_numpy(), device=DEVICE)

    def prepare(rows):
        """训练要用的东西只算一次：每个正样本发生那一刻的用户塔输入、用户、视频、每个视频的 log q。"""
        v = positives(rows)
        count = torch.bincount(v, minlength=n_videos).float()
        return (inputs(rows, rows["time_ms"].to_numpy()), torch.as_tensor(rows["user_id"].to_numpy(), device=DEVICE),
                v, torch.log(count.clamp(min=1) / count.sum()))

    def fit(data, temperature, epochs, use_log_q, seed, after_epoch=None):
        x, u, v, log_q = data
        torch.manual_seed(seed)
        model = TwoTower(vocab).to(DEVICE)
        train(model, x, u, v, items, log_q if use_log_q else None, temperature, epochs,
              after_epoch=(lambda epoch: after_epoch(model)) if after_epoch else None)
        return model

    def tower(model, x):
        with torch.no_grad():
            item_vectors = model.item_vec(items)
        return lambda lo, hi: model.user_vec({k: t[lo:hi].long() for k, t in x.items()}) @ item_vectors.T

    # 1. 在 4 月 26 日之前揭晓的长播上训练，26–28 日的随机曝光上验证，挑温度和训练遍数。两种损失各挑各的
    valid = lv[(lv["is_rand"] == 1) & (lv["date"] >= VALID_FROM) & (lv["date"] < CUTOFF)]
    x_valid, v_valid, valid_users = inputs(valid, valid["time_ms"].to_numpy()), positives(valid), valid["user_id"].to_numpy()
    early = prepare(lv[known < valid_ms])
    tuning = {}
    for variant, use_log_q in (("logq", True), ("plain", False)):
        grid = {}
        for temperature in TEMPERATURES:
            curve = grid[temperature] = []
            fit(early, temperature, MAX_EPOCHS, use_log_q, 0, after_epoch=lambda model: curve.append(
                float(recall_table(valid_users, ranks(tower(model, x_valid), v_valid, x_valid["hist_video"]), (MAIN_K,))[1].mean())))
            print(f"{variant} 温度 {temperature}：验证期 Recall@{MAIN_K} 逐遍 {[round(c, 4) for c in curve]}", flush=True)
        temperature, epochs = max(((t, e + 1) for t, c in grid.items() for e in range(len(c))), key=lambda te: grid[te[0]][te[1] - 1])
        tuning[variant] = {"temperature": temperature, "epochs": epochs, "grid": {f"{t:g}": [round(c, 5) for c in cs] for t, cs in grid.items()}}
        print(f"{variant}：取温度 {temperature}、{epochs} 遍", flush=True)
    del early

    # 2. 用 4 月 29 日之前揭晓的全部长播重训，三个种子
    data = prepare(lv[known < cut_ms])
    models = {variant: [fit(data, tuning[variant]["temperature"], tuning[variant]["epochs"], variant == "logq", seed)
                        for seed in SEEDS] for variant in tuning}
    train_positives = len(data[2])
    del data
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(models["logq"][0].state_dict(), MODEL_PATH)

    # 3. 规则召回要用的统计：都只用请求那一刻之前的数据
    base = day_start_ms(int(events["date"].min()))
    hours = int((events["time_ms"].max() - base) // HOUR_MS) + 2
    def cumulative(at_ms, video_ids):  # 第 h 行：第 h 个小时开始之前的累计次数
        row = np.clip((at_ms - base) // HOUR_MS + 1, 0, hours - 1)
        grid = np.bincount(row * n_videos + video_ids, minlength=hours * n_videos).reshape(hours, n_videos)
        return torch.as_tensor(np.cumsum(grid, axis=0), dtype=torch.float32, device=DEVICE)
    long_views = cumulative(known, lv["video_id"].to_numpy())
    exposures = cumulative(events["time_ms"].to_numpy(), events["video_id"].to_numpy())
    hot = torch.as_tensor(np.bincount(lv["video_id"].to_numpy()[known < cut_ms], minlength=n_videos), dtype=torch.float32, device=DEVICE)
    tie = torch.as_tensor(np.random.default_rng(0).random(n_videos), dtype=torch.float32, device=DEVICE)
    similarity = ItemCF().fit(events[(events["time_ms"] + events["play_time_ms"].fillna(0)).to_numpy() < cut_ms], "long_view",
                              len(users), n_videos).similarity
    similarity = torch.as_tensor(np.vstack([np.zeros((1, n_videos)), similarity]), dtype=torch.float32, device=DEVICE)

    def item_cf(history):
        def score(lo, hi):
            h = history[lo:hi].long()
            total = torch.zeros(len(h), n_videos, device=DEVICE)
            for j in range(h.shape[1]):
                total += similarity[h[:, j]]
            return total
        return score

    results = {"corpus": n_videos, "train_positives": int(train_positives), "tuning": tuning, "test": {}}
    for name, flag in (("random", 1), ("normal", 0)):
        rows = lv[(lv["is_rand"] == flag) & (lv["date"] >= CUTOFF)]
        t = rows["time_ms"].to_numpy()
        x_now, x_cut = inputs(rows, t), inputs(rows, cut_ms)
        exclude = x_now["hist_video"]  # 不管哪一路，都去掉那一刻 Redis 里已有的历史
        target = positives(rows)
        hour = torch.as_tensor((t - base) // HOUR_MS, device=DEVICE)
        rules = {"hot": lambda lo, hi: hot.expand(hi - lo, -1),
                 "hot_24h": lambda lo, hi: long_views[hour[lo:hi]] - long_views[(hour[lo:hi] - 24).clamp(min=0)],
                 "explore": lambda lo, hi: tie - exposures[hour[lo:hi]],
                 "itemcf_frozen": item_cf(x_cut["hist_video"]), "itemcf": item_cf(x_now["hist_video"])}
        rank = {k: ranks(score, target, exclude) for k, score in rules.items()}
        per_seed = {}
        for variant, x, key in (("logq", x_now, "two_tower"), ("logq", x_cut, "two_tower_frozen"), ("plain", x_now, "two_tower_plain")):
            per_seed[key] = [ranks(tower(m, x), target, exclude) for m in models[variant]]
        user_ids = rows["user_id"].to_numpy()
        recall = {k: recall_table(user_ids, r) for k, r in rank.items()}
        for key, seed_ranks in per_seed.items():  # 三个种子的每人召回率取平均
            seeds = [recall_table(user_ids, r) for r in seed_ranks]
            recall[key] = (seeds[0][0], np.mean([s[1] for s in seeds], axis=0))
        # 两路合并：双塔和看了又看轮流各取一个、去重，凑满 K 个
        merged = [recall_table(user_ids, merged_ranks(tower(m, x_now), rules["itemcf"], target, exclude)) for m in models["logq"]]
        recall["merged"] = (merged[0][0], np.mean([m[1] for m in merged], axis=0))
        keys = list(recall)
        main = KS.index(MAIN_K)
        draws = user_bootstrap(np.ones(len(recall[keys[0]][0])), np.vstack([recall[k][1][:, main] for k in keys]), reps=REPS)
        table = {}
        for i, k in enumerate(keys):
            table[k] = {"recall": {str(k_): float(recall[k][1][:, j].mean()) for j, k_ in enumerate(KS)},
                        "ci": [float(v) for v in np.percentile(draws[:, i], [2.5, 97.5])]}
            if k in per_seed:
                table[k]["seeds"] = [float(np.mean(per_user(user_ids, (r < MAIN_K)[:, None])[1])) for r in per_seed[k]]
        def diff(a, b):
            d = draws[:, keys.index(a)] - draws[:, keys.index(b)]
            return [table[a]["recall"][str(MAIN_K)] - table[b]["recall"][str(MAIN_K)], *[float(v) for v in np.percentile(d, [2.5, 97.5])]]
        pairs = [("two_tower", k) for k in keys if k != "two_tower"] + [("itemcf", "itemcf_frozen"), ("merged", "itemcf"), ("hot_24h", "hot")]
        pairs[pairs.index(("two_tower", "merged"))] = ("merged", "two_tower")
        results["test"][name] = {"events": int(len(rows)), "users": int(len(recall[keys[0]][0])),
                                 "random_guess": {str(k_): k_ / n_videos for k_ in KS}, "methods": table,
                                 "diffs": {f"{a} - {b}": diff(a, b) for a, b in pairs}}
        print(f"\n{name}：{len(rows):,} 次长播、{len(recall[keys[0]][0]):,} 个用户。Recall@{KS}", flush=True)
        for k in keys:
            print(f"  {k:18} {[round(table[k]['recall'][str(k_)], 4) for k_ in KS]}  @{MAIN_K} 区间 {[round(v, 4) for v in table[k]['ci']]}")
        for pair, (d, lo, hi) in results["test"][name]["diffs"].items():
            print(f"  {pair:32} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    RESULT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
