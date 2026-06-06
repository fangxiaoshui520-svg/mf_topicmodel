import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.topic_model.validate_btm_outputs import validate_btm_outputs


class ValidateBTMOutputsTests(unittest.TestCase):
    def write_fixture(self, root: Path):
        processed = root / "data" / "processed"
        topics = root / "data" / "topic_features"
        processed.mkdir(parents=True)
        topics.mkdir(parents=True)

        pd.DataFrame(
            {
                "review_id": [1, 2],
                "user_idx": [0, 1],
                "item_idx": [0, 1],
                "rating": [5.0, 4.0],
                "timestamp": [10, 11],
            }
        ).to_csv(processed / "train.csv", index=False)
        pd.DataFrame(
            {
                "review_id": [1, 2, 3],
                "item_idx": [0, 1, 1],
                "review_text": ["fresh scent", "dry skin", "leak text"],
            }
        ).to_csv(processed / "reviews.csv", index=False)
        pd.DataFrame({"item_idx": [0, 1], "item_id": ["a", "b"]}).to_csv(
            processed / "item_mapping.csv", index=False
        )
        pd.DataFrame(
            {
                "review_id": [1, 2],
                "topic_0": [0.7, 0.2],
                "topic_1": [0.3, 0.8],
            }
        ).to_csv(topics / "btm_comment_topic.csv", index=False)
        np.save(topics / "btm_item_topic.npy", np.array([[0.7, 0.3], [0.2, 0.8]]))
        (topics / "btm_topic_words.json").write_text(
            json.dumps({"0": ["fresh"], "1": ["skin"]}),
            encoding="utf-8",
        )
        return processed, topics

    def test_valid_outputs_pass_and_report_shapes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            processed, topics = self.write_fixture(Path(temp_dir))

            stats = validate_btm_outputs(processed, topics, num_topics=2)

        self.assertEqual(stats["comment_topic_shape"], [2, 3])
        self.assertEqual(stats["item_topic_shape"], [2, 2])
        self.assertEqual(stats["train_review_count"], 2)

    def test_comment_topics_must_not_include_non_train_reviews(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            processed, topics = self.write_fixture(Path(temp_dir))
            comment_topics = pd.read_csv(topics / "btm_comment_topic.csv")
            comment_topics.loc[len(comment_topics)] = [3, 0.4, 0.6]
            comment_topics.to_csv(topics / "btm_comment_topic.csv", index=False)

            with self.assertRaisesRegex(ValueError, "train review_id"):
                validate_btm_outputs(processed, topics, num_topics=2)

    def test_item_topics_must_have_expected_shape(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            processed, topics = self.write_fixture(Path(temp_dir))
            np.save(topics / "btm_item_topic.npy", np.array([[0.7, 0.3]]))

            with self.assertRaisesRegex(ValueError, "item topic shape"):
                validate_btm_outputs(processed, topics, num_topics=2)


if __name__ == "__main__":
    unittest.main()
