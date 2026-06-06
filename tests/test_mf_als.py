import unittest

import numpy as np
import pandas as pd

from src.recommender.mf_als import MFALS, MFALSConfig, MFTopicRegALS
from src.evaluation.rating_metrics import rmse


class MFALSTests(unittest.TestCase):
    def test_topic_ridge_solution_includes_topic_prior(self):
        model = MFTopicRegALS(
            config=MFALSConfig(
                latent_dim=2,
                epochs=1,
                lambda_q=1.0,
                lambda_topic=3.0,
                seed=7,
            ),
            item_topics=np.array([[0.25, 0.75]]),
        )
        user_factors = np.array([[1.0, 0.0], [0.0, 1.0]])
        residuals = np.array([1.0, 2.0])

        solved = model.solve_item_vector(user_factors, residuals, item_idx=0)

        expected = np.linalg.solve(
            user_factors.T @ user_factors + 4.0 * np.eye(2),
            user_factors.T @ residuals + 3.0 * np.array([0.25, 0.75]),
        )
        self.assertTrue(np.allclose(solved, expected))

    def test_topic_model_rejects_latent_topic_dimension_mismatch(self):
        ratings = pd.DataFrame(
            {
                "user_idx": [0, 1],
                "item_idx": [0, 1],
                "rating": [5.0, 4.0],
                "timestamp": [1, 1],
                "review_id": [1, 2],
            }
        )
        model = MFTopicRegALS(
            config=MFALSConfig(latent_dim=3, epochs=1),
            item_topics=np.ones((2, 2)) / 2.0,
        )

        with self.assertRaises(ValueError):
            model.fit(ratings, num_users=2, num_items=2)

    def test_als_training_reduces_synthetic_training_rmse(self):
        ratings = pd.DataFrame(
            {
                "user_idx": [0, 0, 1, 1, 2, 2],
                "item_idx": [0, 1, 0, 1, 0, 1],
                "rating": [5.0, 1.0, 4.0, 2.0, 1.0, 5.0],
                "timestamp": [1, 2, 1, 2, 1, 2],
                "review_id": [0, 1, 2, 3, 4, 5],
            }
        )
        model = MFALS(MFALSConfig(latent_dim=2, epochs=1, seed=13))
        model.initialize(ratings, num_users=3, num_items=2)
        before = rmse(ratings["rating"].to_numpy(), model.predict_frame(ratings))

        model.config.epochs = 8
        model.fit(ratings, num_users=3, num_items=2)
        after = rmse(ratings["rating"].to_numpy(), model.predict_frame(ratings))

        self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main()
