import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.topic_explanations import (
    build_explanation_rows,
    build_user_topic_profiles,
    cosine_similarity,
    load_topic_words_for_config,
)


class ScoreModel:
    def predict(self, user_idx: int, item_idx: int) -> float:
        return {2: 5.0, 3: 4.0}.get(item_idx, 1.0)


class TopicExplanationTests(unittest.TestCase):
    def test_user_topic_profile_is_rating_weighted_average(self):
        train = pd.DataFrame(
            {
                "user_idx": [0, 0],
                "item_idx": [0, 1],
                "rating": [5.0, 1.0],
            }
        )
        item_topics = np.array([[1.0, 0.0], [0.0, 1.0]])

        profiles = build_user_topic_profiles(train, item_topics)

        self.assertTrue(np.allclose(profiles[0], np.array([5.0 / 6.0, 1.0 / 6.0])))

    def test_cosine_similarity_is_one_for_identical_vectors(self):
        self.assertEqual(cosine_similarity(np.array([0.2, 0.8]), np.array([0.2, 0.8])), 1.0)

    def test_load_topic_words_for_config_derives_path_from_topic_path(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            topic_path = root / "lda_item_topic.npy"
            words_path = root / "lda_topic_words.json"
            config_path = root / "config.yaml"
            words_path.write_text('{"0": ["hair", "shampoo"]}', encoding="utf-8")
            config_path.write_text(
                f"model: MF_TOPIC_REG\n"
                f"topic_model: LDA\n"
                f"dataset:\n"
                f"  topic_path: {topic_path}\n",
                encoding="utf-8",
            )

            topic_words = load_topic_words_for_config(config_path)

        self.assertEqual(topic_words["0"], ["hair", "shampoo"])

    def test_explanation_rows_include_topic_fields_and_avoid_test_text_for_user_profile(self):
        train = pd.DataFrame(
            {
                "user_idx": [0],
                "item_idx": [0],
                "rating": [5.0],
                "review_id": [10],
            }
        )
        test = pd.DataFrame(
            {
                "user_idx": [0],
                "item_idx": [2],
                "rating": [5.0],
                "review_id": [20],
            }
        )
        reviews = pd.DataFrame(
            {
                "review_id": [10, 20],
                "review_text": ["Loved the shampoo and scent", "Test review should only describe item"],
            }
        )
        item_topics = np.array(
            [
                [0.9, 0.1],
                [0.0, 1.0],
                [0.8, 0.2],
                [0.1, 0.9],
            ]
        )
        topic_words = {"0": ["hair", "shampoo"], "1": ["soap", "scent"]}

        rows = build_explanation_rows(
            model=ScoreModel(),
            train=train,
            test=test,
            reviews=reviews,
            item_topics=item_topics,
            topic_words=topic_words,
            num_items=4,
            top_users=1,
            top_items=2,
            positive_threshold=4.0,
        )

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertIn("hair", row["topic_words"])
        self.assertIn("topic_", row["user_top_topics"])
        self.assertIn("topic_", row["item_top_topics"])
        self.assertIn("推荐该商品的主要原因是", row["explanation_text"])
        self.assertIn("Loved the shampoo", row["user_history_review_excerpt"])
        self.assertNotIn("Test review should only describe item", row["user_history_review_excerpt"])


if __name__ == "__main__":
    unittest.main()
