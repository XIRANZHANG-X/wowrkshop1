"""向量检索：精确检索和近似检索（IVF、HNSW）比召回率和耗时。

用法：python -m src.ann      结果写入 docs/results/ann.json（先跑 python -m src.recall，训练好双塔）

7,583 个视频逐个算内积，一次查询不到 1 毫秒，用不上近似检索。线上的库有上亿个视频，
所以这里把库放大到 100 万个：在每个真实视频向量旁边撒点（加噪声再归一化），用真实用户的向量来查。
- 精确检索：逐个算内积，取最大的 K 个，当作标准答案。
- IVF：先用 k-means 把库分成 nlist 个桶，查询时只翻离它最近的 nprobe 个桶。手写了一版，也跑 FAISS 的。
- HNSW：多层近邻图，从最上层往下贪心地走；efSearch 是每层留几个候选，越大越准、越慢。
召回率 = 近似检索的前 K 个里，有几成也在精确检索的前 K 个里。耗时都按单线程、一次查一个来量，像线上一个请求一个请求地来。
"""
import json
import time
from pathlib import Path

import numpy as np

K, CORPUS, QUERIES, NOISE, NLIST = 100, 1_000_000, 1000, 0.06, 1024
NPROBES, EF_SEARCH, EF_CONSTRUCTION = (1, 4, 16, 64), (64, 128, 256, 512, 1024), 200
RESULT = Path("docs/results/ann.json")


def exact_search(vectors, queries, k, chunk=64):
    """逐个算内积。返回 (分数, 编号)，每行从大到小。查询分批算，免得一次占太多内存。"""
    scores, ids = [], []
    for lo in range(0, len(queries), chunk):
        s = queries[lo:lo + chunk] @ vectors.T
        top = np.argpartition(-s, k - 1, axis=1)[:, :k]
        part = np.take_along_axis(s, top, axis=1)
        order = np.argsort(-part, axis=1, kind="stable")
        scores.append(np.take_along_axis(part, order, axis=1))
        ids.append(np.take_along_axis(top, order, axis=1))
    return np.vstack(scores), np.vstack(ids)


def overlap(found, truth):
    """每个查询找到的结果里有几成在标准答案里，再对查询求平均。"""
    return float(np.mean([len(np.intersect1d(f, t)) / truth.shape[1] for f, t in zip(found, truth)]))


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class IVF:
    """倒排文件索引。k-means 按内积分桶（中心归一化，所以是球面 k-means），每个桶记下自己的成员。"""

    def __init__(self, nlist, seed=0, iterations=10, sample=100_000):
        self.nlist, self.seed, self.iterations, self.sample = nlist, seed, iterations, sample

    def assign(self, vectors, chunk=65536):
        return np.concatenate([np.argmax(vectors[lo:lo + chunk] @ self.centroids.T, axis=1)
                               for lo in range(0, len(vectors), chunk)])

    def fit(self, vectors):
        rng = np.random.default_rng(self.seed)
        train = vectors[rng.choice(len(vectors), min(self.sample, len(vectors)), replace=False)]
        self.centroids = normalize(train[rng.choice(len(train), self.nlist, replace=False)].astype(np.float64)).astype(np.float32)
        for _ in range(self.iterations):
            label = self.assign(train)
            sums = np.zeros_like(self.centroids, dtype=np.float64)
            np.add.at(sums, label, train)
            empty = np.bincount(label, minlength=self.nlist) == 0
            sums[empty] = train[rng.choice(len(train), empty.sum())]  # 空桶换一个随机点重新开始
            self.centroids = normalize(sums).astype(np.float32)
        label = self.assign(vectors)
        self.order = np.argsort(label, kind="stable")
        self.offsets = np.concatenate([[0], np.cumsum(np.bincount(label, minlength=self.nlist))])
        self.lists = [self.order[self.offsets[b]:self.offsets[b + 1]] for b in range(self.nlist)]
        # 同一个桶的向量挨着放：查询时一段一段连续地读，不用从整个库里东挑西拣。FAISS 的倒排表也是这样存的
        self.packed = np.ascontiguousarray(vectors[self.order])
        return self

    def search(self, queries, k, nprobe):
        """只翻最近的 nprobe 个桶。返回 (分数, 编号)；候选不够 k 个时，空位是 (-inf, -1)。"""
        probe = np.argsort(-(queries @ self.centroids.T), axis=1)[:, :nprobe]
        scores = np.full((len(queries), k), -np.inf, dtype=np.float32)
        ids = np.full((len(queries), k), -1, dtype=np.int64)
        for q, buckets in enumerate(probe):
            members = np.concatenate([self.lists[b] for b in buckets])
            s = np.concatenate([self.packed[self.offsets[b]:self.offsets[b + 1]] @ queries[q] for b in buckets])
            take = min(k, len(s))
            top = np.argpartition(-s, take - 1)[:take]
            top = top[np.argsort(-s[top], kind="stable")]
            scores[q, :take], ids[q, :take] = s[top], members[top]
        return scores, ids


def per_query_ms(search, queries, repeat=1):
    """一次查一个，量平均每次多少毫秒。"""
    started = time.perf_counter()
    for _ in range(repeat):
        for q in queries:
            search(q[None, :])
    return (time.perf_counter() - started) * 1000 / (len(queries) * repeat)


def main():
    import faiss
    import torch
    from threadpoolctl import threadpool_limits

    from src.dataset import base_vocab, load
    from src.freshness import day_start_ms
    from src.recall import MODEL_PATH, TwoTower, item_table, liked_table, user_inputs
    from src.train import CUTOFF

    events, videos, users = load()
    model = TwoTower(base_vocab(videos, users))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    rng = np.random.default_rng(0)
    with torch.no_grad():
        real = model.item_vec({k: torch.as_tensor(v).long() for k, v in item_table(videos).items()}).numpy()
        people = rng.choice(len(users), QUERIES, replace=False)
        x = user_inputs(people, np.full(QUERIES, day_start_ms(CUTOFF)), users, videos, liked_table(events))
        queries = model.user_vec({k: torch.as_tensor(np.asarray(v)).long() for k, v in x.items()}).numpy()
    parent = rng.integers(len(real), size=CORPUS - len(real))
    corpus = np.vstack([real, normalize(real[parent] + NOISE * rng.normal(size=(len(parent), real.shape[1])))]).astype(np.float32)
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    print(f"库 {len(corpus):,} 个向量（其中真实视频 {len(real):,} 个），查询 {QUERIES} 个真实用户", flush=True)

    results = {"k": K, "corpus": len(corpus), "real_videos": len(real), "queries": QUERIES, "noise": NOISE, "methods": []}
    def record(method, params, found, ms, build_s=None):
        results["methods"].append({"method": method, "params": params, "recall": overlap(found, truth), "ms": ms, "build_s": build_s})
        print(f"{method:14} {str(params):22} 召回率 {results['methods'][-1]['recall']:.3f}  每次 {ms:.3f} 毫秒"
              + (f"  建索引 {build_s:.1f} 秒" if build_s is not None else ""), flush=True)

    _, truth = exact_search(corpus, queries, K)  # 标准答案，多线程算
    sample = queries[:200]  # 量耗时用前 200 个查询，召回率用全部 1000 个
    with threadpool_limits(1):
        faiss.omp_set_num_threads(1)
        small = per_query_ms(lambda q: exact_search(real, q, K), sample)
        results["real_corpus_exact_ms"] = small
        print(f"只有真实的 {len(real):,} 个视频时，精确检索每次 {small:.3f} 毫秒", flush=True)
        record("精确（numpy）", {}, truth, per_query_ms(lambda q: exact_search(corpus, q, K), sample[:50]))
        flat = faiss.IndexFlatIP(corpus.shape[1])
        flat.add(corpus)
        record("精确（FAISS）", {}, flat.search(queries, K)[1], per_query_ms(lambda q: flat.search(q, K), sample))

        for iterations in (10, 25):  # FAISS 的 k-means 默认迭代 25 次；比一比分桶的质量差多少
            started = time.perf_counter()
            ivf = IVF(NLIST, iterations=iterations).fit(corpus)
            build = time.perf_counter() - started
            for nprobe in NPROBES:
                record("IVF（手写）", {"nlist": NLIST, "iterations": iterations, "nprobe": nprobe}, ivf.search(queries, K, nprobe)[1],
                       per_query_ms(lambda q: ivf.search(q, K, nprobe), sample), build)

        started = time.perf_counter()
        index = faiss.IndexIVFFlat(faiss.IndexFlatIP(corpus.shape[1]), corpus.shape[1], NLIST, faiss.METRIC_INNER_PRODUCT)
        index.train(corpus[rng.choice(len(corpus), 100_000, replace=False)])
        index.add(corpus)
        build = time.perf_counter() - started
        for nprobe in NPROBES:
            index.nprobe = nprobe
            record("IVF（FAISS）", {"nlist": NLIST, "nprobe": nprobe}, index.search(queries, K)[1],
                   per_query_ms(lambda q: index.search(q, K), sample), build)

        faiss.omp_set_num_threads(8)  # 建图用多线程，只影响建索引的时间
        started = time.perf_counter()
        hnsw = faiss.IndexHNSWFlat(corpus.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = EF_CONSTRUCTION
        hnsw.add(corpus)
        build = time.perf_counter() - started
        faiss.omp_set_num_threads(1)
        for ef in EF_SEARCH:
            hnsw.hnsw.efSearch = ef
            record("HNSW（FAISS）", {"M": 32, "efConstruction": EF_CONSTRUCTION, "efSearch": ef}, hnsw.search(queries, K)[1],
                   per_query_ms(lambda q: hnsw.search(q, K), sample), build)
    RESULT.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
