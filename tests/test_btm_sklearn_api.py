import sys
import types
import unittest

import numpy as np

from src.topic_model.btm_model import train_btm_topic_matrix


class FakeBTMClassifier:
    last_instance = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        FakeBTMClassifier.last_instance = self

    def fit_transform(self, texts):
        self.texts = texts
        return np.array([[0.7, 0.3], [0.2, 0.8]])

    def get_topic_words(self, n_words=10):
        return [[("scent", 0.8), ("fresh", 0.2)], [("skin", 0.9), ("dry", 0.1)]]


class BTMSklearnAPITests(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop("bitermplus", None)
        FakeBTMClassifier.last_instance = None

    def test_train_btm_uses_btmclassifier_sklearn_compatible_api(self):
        fake_module = types.SimpleNamespace(BTMClassifier=FakeBTMClassifier)
        sys.modules["bitermplus"] = fake_module

        topic_matrix, topic_words = train_btm_topic_matrix(
            texts=["fresh scent", "dry skin"],
            num_topics=2,
            iterations=25,
            seed=9,
            top_words=2,
        )

        self.assertTrue(np.allclose(topic_matrix, [[0.7, 0.3], [0.2, 0.8]]))
        self.assertEqual(topic_words, {"0": ["scent", "fresh"], "1": ["skin", "dry"]})
        self.assertEqual(FakeBTMClassifier.last_instance.kwargs["n_topics"], 2)
        self.assertEqual(FakeBTMClassifier.last_instance.kwargs["max_iter"], 25)
        self.assertEqual(FakeBTMClassifier.last_instance.kwargs["random_state"], 9)

    def test_bitermplus_without_btmclassifier_is_rejected(self):
        sys.modules["bitermplus"] = types.SimpleNamespace()

        with self.assertRaisesRegex(RuntimeError, "BTMClassifier"):
            train_btm_topic_matrix(texts=["fresh scent"], num_topics=2)


if __name__ == "__main__":
    unittest.main()
