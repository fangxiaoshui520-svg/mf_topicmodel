import unittest

import numpy as np
import pandas as pd

from src.topic_model.btm_model import run_btm
from src.topic_model.lda_model import run_lda
from src.topic_model.text_utils import select_train_reviews, tokenize
from src.topic_model.topic_outputs import build_item_topic_matrix, make_comment_topic_frame


class TopicPipelineTests(unittest.TestCase):
    def test_tokenize_keeps_domain_words_and_removes_common_noise(self):
        tokens = tokenize("This shampoo is very fresh, fresh, and good for dry skin!")

        self.assertIn("shampoo", tokens)
        self.assertIn("fresh", tokens)
        self.assertIn("skin", tokens)
        self.assertNotIn("this", tokens)
        self.assertNotIn("and", tokens)

    def test_select_train_reviews_prevents_valid_test_text_leakage(self):
        reviews = pd.DataFrame(
            {
                "review_id": [1, 2, 3],
                "item_idx": [0, 0, 1],
                "review_text": ["train text", "valid text", "test text"],
            }
        )
        train = pd.DataFrame({"review_id": [1]})

        selected = select_train_reviews(reviews, train)

        self.assertEqual(selected["review_id"].tolist(), [1])
        self.assertEqual(selected["review_text"].tolist(), ["train text"])

    def test_comment_and_item_topic_outputs_are_normalized(self):
        train_reviews = pd.DataFrame(
            {
                "review_id": [10, 11, 12],
                "item_idx": [0, 0, 2],
            }
        )
        topic_matrix = np.array(
            [
                [2.0, 2.0],
                [1.0, 3.0],
                [0.0, 5.0],
            ]
        )

        comment_topics = make_comment_topic_frame(train_reviews["review_id"], topic_matrix)
        item_topics = build_item_topic_matrix(
            train_reviews=train_reviews,
            comment_topics=comment_topics,
            num_items=4,
            num_topics=2,
        )

        self.assertTrue(np.allclose(comment_topics[["topic_0", "topic_1"]].sum(axis=1), 1.0))
        self.assertEqual(item_topics.shape, (4, 2))
        self.assertTrue(np.allclose(item_topics[0], [0.375, 0.625]))
        self.assertTrue(np.allclose(item_topics[1], [0.5, 0.5]))
        self.assertTrue(np.allclose(item_topics[2], [0.0, 1.0]))

    def test_lda_and_btm_accept_custom_output_prefix(self):
        lda_args = run_lda.__annotations__
        btm_args = run_btm.__annotations__

        self.assertIn("output_prefix", lda_args)
        self.assertIn("output_prefix", btm_args)


if __name__ == "__main__":
    unittest.main()
