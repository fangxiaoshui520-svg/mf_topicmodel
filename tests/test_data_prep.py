import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.preprocess import (
    apply_k_core,
    build_comment_topics_to_item_topics,
    load_reviews,
    map_review_record,
)
from src.split_data import split_by_user_time


class DataPrepTests(unittest.TestCase):
    def test_map_review_record_keeps_each_comment_as_one_sample(self):
        record = {
            "reviewerID": "u1",
            "asin": "i1",
            "overall": 5.0,
            "summary": "Great scent",
            "reviewText": "Soft and clean.",
            "unixReviewTime": 10,
        }

        row = map_review_record(record)

        self.assertEqual(
            row,
            {
                "user_id": "u1",
                "item_id": "i1",
                "rating": 5.0,
                "timestamp": 10,
                "review_text": "Great scent Soft and clean.",
            },
        )

    def test_load_reviews_drops_empty_text_without_grouping_comments(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_path = Path(temp_dir) / "reviews.json"
            raw_path.write_text(
                "\n".join(
                    [
                        '{"reviewerID":"u1","asin":"i1","overall":5,"summary":"Fresh","reviewText":"Nice","unixReviewTime":1}',
                        '{"reviewerID":"u1","asin":"i1","overall":4,"summary":"Still fresh","reviewText":"Again","unixReviewTime":2}',
                        '{"reviewerID":"u2","asin":"i2","overall":3,"summary":"","reviewText":"","unixReviewTime":3}',
                    ]
                ),
                encoding="utf-8",
            )

            reviews = load_reviews(raw_path)

        self.assertEqual(len(reviews), 2)
        self.assertEqual(reviews["review_text"].tolist(), ["Fresh Nice", "Still fresh Again"])
        self.assertEqual(reviews["item_id"].tolist(), ["i1", "i1"])

    def test_apply_k_core_iteratively_filters_users_and_items(self):
        rows = []
        for user in ["u1", "u2", "u3"]:
            for item in ["i1", "i2", "i3"]:
                rows.append(
                    {
                        "user_id": user,
                        "item_id": item,
                        "rating": 5.0,
                        "timestamp": 1,
                        "review_text": f"{user} {item}",
                    }
                )
        rows.append(
            {
                "user_id": "u4",
                "item_id": "i1",
                "rating": 5.0,
                "timestamp": 1,
                "review_text": "extra",
            }
        )
        data = pd.DataFrame(rows)

        filtered = apply_k_core(data, min_user_interactions=3, min_item_interactions=3)

        self.assertEqual(set(filtered["user_id"]), {"u1", "u2", "u3"})
        self.assertEqual(set(filtered["item_id"]), {"i1", "i2", "i3"})
        self.assertEqual(len(filtered), 9)

    def test_split_by_user_time_uses_leave_one_out_for_five_core_users(self):
        rows = [
            {
                "user_idx": 0,
                "item_idx": item,
                "rating": 5.0,
                "timestamp": item,
                "review_id": item,
                "review_text": f"text {item}",
            }
            for item in range(5)
        ]
        data = pd.DataFrame(rows)

        train, valid, test = split_by_user_time(data)

        self.assertEqual(train["timestamp"].tolist(), [0, 1, 2])
        self.assertEqual(valid["timestamp"].tolist(), [3])
        self.assertEqual(test["timestamp"].tolist(), [4])

    def test_comment_topic_average_builds_item_theta_without_text_aggregation(self):
        reviews = pd.DataFrame(
            {
                "review_id": [0, 1, 2],
                "item_idx": [0, 0, 1],
                "review_text": ["short a", "short b", "short c"],
            }
        )
        comment_topics = pd.DataFrame(
            {
                "review_id": [0, 1, 2],
                "topic_0": [0.8, 0.2, 0.1],
                "topic_1": [0.2, 0.8, 0.9],
            }
        )

        item_topics = build_comment_topics_to_item_topics(reviews, comment_topics)

        self.assertEqual(item_topics.shape, (2, 2))
        self.assertEqual(item_topics.loc[0].tolist(), [0.5, 0.5])
        self.assertEqual(item_topics.loc[1].tolist(), [0.1, 0.9])


if __name__ == "__main__":
    unittest.main()
