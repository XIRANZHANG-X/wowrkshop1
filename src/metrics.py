"""离线评估指标。两个指标都只在每个用户内部比较，不受"有的用户本来就爱看"影响。"""
import numpy as np
import pandas as pd


def _frame(user_ids, labels, scores):
    return pd.DataFrame({"user": np.asarray(user_ids), "label": np.asarray(labels, dtype=float),
                         "score": np.asarray(scores, dtype=float)})


def user_auc(user_ids, labels, scores, within=None):
    """每个用户的 AUC。返回 (用户编号, 曝光数, AUC) 三个数组，按用户编号排序。

    只有正样本或只有负样本的用户算不出 AUC，不返回。是否返回只看标签，不看分数，
    所以几种方法在同一批曝光上打分时，返回的用户一一对应。
    AUC 的含义：随便挑一个正样本和一个负样本，模型把正样本排在前面的概率，打平算一半。

    within 可选，比如每条曝光所在的 10 分钟。给了就只在同一个用户、同一个 within 里比较：
    每组算一个 AUC，再按组的曝光数合成这个用户的。模型一直在更新时必须这样算，
    因为不同时段的分数来自不同版本的模型，尺度不同，放在一起排没有意义（见 prequential.py）。
    """
    df = _frame(user_ids, labels, scores)
    keys = ["user"]
    if within is not None:
        df["within"] = np.asarray(within)
        keys.append("within")
    # 正样本的名次之和，减去"正样本全排在最后"时的最小名次和，就是排对的正负样本对数
    df["positive_rank"] = df.groupby(keys)["score"].rank() * df["label"]
    groups = df.groupby(keys).agg(n=("label", "size"), pos=("label", "sum"), rank_sum=("positive_rank", "sum"))
    groups["neg"] = groups["n"] - groups["pos"]
    groups = groups[(groups["pos"] > 0) & (groups["neg"] > 0)]
    correct_pairs = groups["rank_sum"] - groups["pos"] * (groups["pos"] + 1) / 2
    groups["weighted"] = correct_pairs / (groups["pos"] * groups["neg"]) * groups["n"]
    per_user = groups.groupby(level="user")[["n", "weighted"]].sum()
    return per_user.index.to_numpy(), per_user["n"].to_numpy(), (per_user["weighted"] / per_user["n"]).to_numpy()


def gauc(user_ids, labels, scores, within=None):
    """每个用户各算一个 AUC，再按曝光数加权平均。within 的含义见 user_auc。"""
    _, n, auc = user_auc(user_ids, labels, scores, within)
    return float(np.average(auc, weights=n))


def user_bootstrap(n, aucs, reps=1000, seed=0):
    """按用户重抽样，看 GAUC 会因为"碰巧抽到哪些用户"晃动多少。

    n 是每个用户的曝光数；aucs 是 (方法数, 用户数) 的每用户 AUC，用户顺序要一致。
    每次有放回地抽同样多的用户，抽到几次就算几份。返回 (reps, 方法数) 的 GAUC。
    同一次里所有方法用同一批用户，所以两列相减就是配对比较：
    两种方法在同一个用户身上往往同好同坏，相减后这部分抵消，区间比各算各的窄。
    """
    rng = np.random.default_rng(seed)
    n, aucs = np.asarray(n, dtype=float), np.atleast_2d(np.asarray(aucs, dtype=float))
    draws = np.empty((reps, len(aucs)))
    for i in range(reps):
        weight = np.bincount(rng.integers(0, len(n), len(n)), minlength=len(n)) * n
        draws[i] = aucs @ weight / weight.sum()
    return draws


def top_share_rate(user_ids, labels, scores, share=0.2):
    """假如每个用户只放出模型打分最高的 share 比例的曝光，这些曝光的正样本率是多少。"""
    # 先打乱再排名，避免分数打平时谁排在前面由原始行序决定
    df = _frame(user_ids, labels, scores).sample(frac=1, random_state=0)
    by_user = df.groupby("user")["score"]
    rank = by_user.rank(ascending=False, method="first")
    quota = np.ceil(by_user.transform("size") * share)
    return float(df.loc[rank <= quota, "label"].mean())
