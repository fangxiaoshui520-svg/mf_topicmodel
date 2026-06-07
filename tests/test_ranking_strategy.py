import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.evaluation.ranking_metrics import build_candidate_items, evaluate_topk
from src.recommender.train import build_result_row, upsert_metrics


class ConstantModel:
    def predict(self, user_idx: int, item_idx: int) -> float:
        return float(item_idx)


class RankingStrategyTests(unittest.TestCase):
    def setUp(self):
        self.train_by_user = {0: {0, 1}, 1: {3}}

    def test_all_candidate_uses_all_uninteracted_items(self):
        candidates = build_candidate_items(
            user_idx=0,
            positive_items={2},
            train_by_user=self.train_by_user,
            num_items=6,
            num_negative="all",
            negative_seed=42,
        )

        self.assertEqual(candidates, [2, 3, 4, 5])

    def test_fixed_negative_sampling_is_reproducible(self):
        first = build_candidate_items(
            user_idx=1,
            positive_items={4},
            train_by_user=self.train_by_user,
            num_items=10,
            num_negative=3,
            negative_seed=42,
        )
        second = build_candidate_items(
            user_idx=1,
            positive_items={4},
            train_by_user=self.train_by_user,
            num_items=10,
            num_negative=3,
            negative_seed=42,
        )

        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertIn(4, first)

    def test_fixed_negative_sampling_caps_to_available_negatives(self):
        candidates = build_candidate_items(
            user_idx=0,
            positive_items={2},
            train_by_user=self.train_by_user,
            num_items=4,
            num_negative=99,
            negative_seed=42,
        )

        self.assertEqual(candidates, [2, 3])

    def test_evaluate_topk_records_candidate_metadata(self):
        train = pd.DataFrame({"user_idx": [0, 0], "item_idx": [0, 1], "rating": [5.0, 4.0]})
        test = pd.DataFrame({"user_idx": [0], "item_idx": [2], "rating": [5.0]})

        metrics = evaluate_topk(
            model=ConstantModel(),
            train=train,
            test=test,
            num_items=5,
            k=2,
            num_negative="all",
            negative_seed=77,
        )

        self.assertEqual(metrics["candidate_strategy"], "all_candidate")
        self.assertEqual(metrics["num_negative"], "all")
        self.assertEqual(metrics["negative_seed"], 77)

    def test_upsert_metrics_keeps_rows_for_different_candidate_strategies(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "metrics.csv"
            base_row = {
                "model": "MF",
                "topic_model": "",
                "num_topics": 20,
                "latent_dim": 20,
                "lambda_topic": 0.0,
                "candidate_strategy": "fixed_negative_sampling",
                "num_negative": 20,
                "negative_seed": 42,
                "RMSE": 1.0,
            }
            all_row = {**base_row, "candidate_strategy": "all_candidate", "num_negative": "all", "RMSE": 0.9}

            upsert_metrics(output_path, base_row)
            upsert_metrics(output_path, all_row)
            saved = pd.read_csv(output_path)

        self.assertEqual(len(saved), 2)
        self.assertEqual(set(saved["candidate_strategy"]), {"fixed_negative_sampling", "all_candidate"})

    def test_upsert_metrics_treats_integer_and_float_negative_counts_as_same_key(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "metrics.csv"
            existing = pd.DataFrame(
                [
                    {
                        "model": "MF",
                        "topic_model": "",
                        "candidate_strategy": "fixed_negative_sampling",
                        "num_negative": 20.0,
                        "RMSE": 1.0,
                    }
                ]
            )
            existing.to_csv(output_path, index=False)

            upsert_metrics(
                output_path,
                {
                    "model": "MF",
                    "topic_model": "",
                    "candidate_strategy": "fixed_negative_sampling",
                    "num_negative": 20,
                    "RMSE": 0.9,
                },
            )
            saved = pd.read_csv(output_path)

        self.assertEqual(len(saved), 1)
        self.assertEqual(saved.loc[0, "RMSE"], 0.9)

    def test_result_row_includes_experiment_metadata(self):
        config = {
            "model": "MF_TOPIC_REG",
            "topic_model": "LDA",
            "experiment": {
                "id": "ablation_lda_k20_lam0p05_seed42",
                "type": "ablation",
            },
            "dataset": {"topic_path": "data/topic_features/grid/lda_k20_seed42_item_topic.npy"},
            "training": {"latent_dim": 20, "num_topics": 20, "seed": 42},
            "regularization": {"lambda_topic": 0.05},
        }

        row = build_result_row(config, {"RMSE": 0.5})

        self.assertEqual(row["experiment_id"], "ablation_lda_k20_lam0p05_seed42")
        self.assertEqual(row["experiment_type"], "ablation")
        self.assertEqual(row["seed"], 42)
        self.assertEqual(row["K"], 20)
        self.assertEqual(row["topic_path"], "data/topic_features/grid/lda_k20_seed42_item_topic.npy")

    def test_upsert_metrics_keeps_rows_for_different_seeds_and_lambdas(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "metrics.csv"
            base_row = {
                "experiment_id": "sensitivity_lda_k20_lam0p01_seed42",
                "experiment_type": "sensitivity",
                "model": "MF_TOPIC_REG",
                "topic_model": "LDA",
                "K": 20,
                "latent_dim": 20,
                "seed": 42,
                "lambda_topic": 0.01,
                "candidate_strategy": "all_candidate",
                "num_negative": "all",
                "negative_seed": 42,
                "RMSE": 1.0,
            }
            seed_row = {**base_row, "experiment_id": "sensitivity_lda_k20_lam0p01_seed2024", "seed": 2024}
            lambda_row = {**base_row, "experiment_id": "sensitivity_lda_k20_lam0p05_seed42", "lambda_topic": 0.05}

            upsert_metrics(output_path, base_row)
            upsert_metrics(output_path, seed_row)
            upsert_metrics(output_path, lambda_row)
            saved = pd.read_csv(output_path)

        self.assertEqual(len(saved), 3)


if __name__ == "__main__":
    unittest.main()
