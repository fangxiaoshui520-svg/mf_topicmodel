import unittest

import pandas as pd

from src.split_data import make_warm_start_splits


class WarmSplitTests(unittest.TestCase):
    def test_warm_start_splits_keep_only_items_seen_in_train(self):
        train = pd.DataFrame(
            {
                "review_id": [1, 2],
                "user_idx": [0, 1],
                "item_idx": [10, 11],
                "rating": [5.0, 4.0],
                "timestamp": [1, 1],
            }
        )
        valid = pd.DataFrame(
            {
                "review_id": [3, 4],
                "user_idx": [0, 1],
                "item_idx": [10, 99],
                "rating": [5.0, 4.0],
                "timestamp": [2, 2],
            }
        )
        test = pd.DataFrame(
            {
                "review_id": [5, 6, 7],
                "user_idx": [0, 1, 2],
                "item_idx": [11, 12, 99],
                "rating": [5.0, 4.0, 5.0],
                "timestamp": [3, 3, 3],
            }
        )

        valid_warm, test_warm, stats = make_warm_start_splits(train, valid, test)

        self.assertEqual(valid_warm["item_idx"].tolist(), [10])
        self.assertEqual(test_warm["item_idx"].tolist(), [11])
        self.assertEqual(stats["valid_cold_rows_removed"], 1)
        self.assertEqual(stats["test_cold_rows_removed"], 2)


if __name__ == "__main__":
    unittest.main()
