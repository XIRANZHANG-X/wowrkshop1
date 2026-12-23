import unittest

import pandas as pd

from src.run_join import kept_share


class KeptShareTest(unittest.TestCase):
    def test_share_of_real_long_views_that_made_it_into_the_samples(self):
        events = pd.DataFrame({
            "exposure_id": [1, 2, 3, 4, 5],
            "long_view": [1, 1, 1, 1, 0],
            "duration_ms": [10_000, 10_000, 200_000, 200_000, 200_000],
        })
        # 曝光 3 的长播没等到；行序故意打乱
        samples = pd.DataFrame({"exposure_id": [5, 4, 3, 2, 1], "long_view": [0, 1, 0, 1, 1]})
        kept = kept_share(events, samples)
        self.assertAlmostEqual(kept["全部"], 3 / 4)
        self.assertAlmostEqual(kept["≤30秒"], 1.0)
        self.assertAlmostEqual(kept["2–5分钟"], 1 / 2)

    def test_unknown_duration_counts_only_in_the_total(self):
        events = pd.DataFrame({"exposure_id": [1, 2], "long_view": [1, 1], "duration_ms": [None, 10_000]})
        samples = pd.DataFrame({"exposure_id": [1, 2], "long_view": [0, 1]})
        kept = kept_share(events, samples)
        self.assertAlmostEqual(kept["全部"], 1 / 2)
        self.assertAlmostEqual(kept["≤30秒"], 1.0)


if __name__ == "__main__":
    unittest.main()
