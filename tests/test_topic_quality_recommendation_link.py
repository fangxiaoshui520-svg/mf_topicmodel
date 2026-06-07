import unittest

import pandas as pd

from src.analysis.topic_quality_recommendation_link import build_quality_recommendation_link


class TopicQualityRecommendationLinkTests(unittest.TestCase):
    def test_link_selects_best_lambda_by_ndcg_and_reports_spearman_columns(self):
        quality = pd.DataFrame(
            [
                {"topic_model": "LDA", "K": 5, "coherence_umass_mean": -10.0, "topic_diversity": 0.8},
                {"topic_model": "LDA", "K": 10, "coherence_umass_mean": -8.0, "topic_diversity": 0.7},
            ]
        )
        recommendation = pd.DataFrame(
            [
                {"topic_model": "LDA", "K": 5, "lambda_topic": 0.01, "NDCG@10_mean": 0.4, "RMSE_mean": 1.0},
                {"topic_model": "LDA", "K": 5, "lambda_topic": 0.05, "NDCG@10_mean": 0.5, "RMSE_mean": 0.9},
                {"topic_model": "LDA", "K": 10, "lambda_topic": 0.01, "NDCG@10_mean": 0.6, "RMSE_mean": 0.8},
            ]
        )

        linked = build_quality_recommendation_link(quality, recommendation)

        self.assertEqual(len(linked), 2)
        self.assertEqual(linked.loc[linked["K"] == 5, "best_lambda_topic"].iloc[0], 0.05)
        self.assertIn("spearman_coherence_ndcg", linked.columns)
        self.assertIn("spearman_diversity_ndcg", linked.columns)


if __name__ == "__main__":
    unittest.main()
