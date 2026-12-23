"""向量检索的测试：手写的 IVF 在探查全部桶时必须和精确检索一样。"""
import unittest

import numpy as np

from src.ann import IVF, exact_search, overlap


class AnnTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.vectors = rng.normal(size=(500, 8)).astype(np.float32)
        self.queries = rng.normal(size=(20, 8)).astype(np.float32)

    def test_exact_search_returns_the_largest_inner_products_in_order(self):
        scores, ids = exact_search(self.vectors, self.queries, 5)
        brute = np.argsort(-(self.queries @ self.vectors.T), axis=1)[:, :5]
        np.testing.assert_array_equal(ids, brute)
        self.assertTrue(np.all(np.diff(scores, axis=1) <= 0))

    def test_every_vector_lands_in_exactly_one_bucket(self):
        ivf = IVF(nlist=16, seed=0).fit(self.vectors)
        np.testing.assert_array_equal(np.sort(np.concatenate(ivf.lists)), np.arange(len(self.vectors)))

    def test_probing_every_bucket_is_exact(self):
        ivf = IVF(nlist=16, seed=0).fit(self.vectors)
        _, found = ivf.search(self.queries, 5, nprobe=16)
        _, truth = exact_search(self.vectors, self.queries, 5)
        np.testing.assert_array_equal(found, truth)

    def test_probing_fewer_buckets_finds_fewer(self):
        ivf = IVF(nlist=16, seed=0).fit(self.vectors)
        _, truth = exact_search(self.vectors, self.queries, 10)
        few = overlap(ivf.search(self.queries, 10, nprobe=1)[1], truth)
        many = overlap(ivf.search(self.queries, 10, nprobe=8)[1], truth)
        self.assertLess(few, many)
        self.assertLessEqual(many, 1.0)

    def test_overlap_counts_shared_ids_per_query(self):
        self.assertAlmostEqual(overlap(np.array([[1, 2], [3, 4]]), np.array([[2, 9], [3, 4]])), 0.75)


if __name__ == "__main__":
    unittest.main()
