import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.generate_experiment_grid import build_experiment_plan, write_experiment_files
from src.analysis.summarize_experiments import summarize_metrics


class ExperimentGridTests(unittest.TestCase):
    def test_experiment_plan_contains_expected_grid_sizes(self):
        plan = build_experiment_plan()

        self.assertEqual(len(plan.experiments), 144)
        self.assertEqual(len(plan.topic_jobs), 24)
        self.assertEqual(
            len([row for row in plan.experiments if row["experiment_type"] == "ablation"]),
            12,
        )
        self.assertEqual(
            len([row for row in plan.experiments if row["experiment_type"] == "sensitivity"]),
            120,
        )
        self.assertEqual(
            len([row for row in plan.experiments if row["experiment_type"] == "mf_baseline"]),
            12,
        )

    def test_write_experiment_files_creates_manifest_and_configs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            plan = build_experiment_plan(seeds=[42], topic_counts=[5], lambdas=[0.01])

            write_experiment_files(root, plan)

            manifest = pd.read_csv(root / "results" / "experiment_manifest.csv")
            topic_jobs = pd.read_csv(root / "results" / "topic_jobs.csv")
            first_config = root / manifest.loc[0, "config_path"]

            self.assertEqual(len(manifest), 7)
            self.assertEqual(len(topic_jobs), 2)
            self.assertTrue(first_config.exists())
            self.assertIn("experiment:", first_config.read_text(encoding="utf-8"))

    def test_summarize_metrics_reports_mean_and_std_by_experiment_group(self):
        raw = pd.DataFrame(
            [
                {
                    "experiment_type": "ablation",
                    "model": "MF_TOPIC_REG",
                    "topic_model": "LDA",
                    "K": 20,
                    "lambda_topic": 0.05,
                    "RMSE": 1.0,
                    "NDCG@10": 0.4,
                },
                {
                    "experiment_type": "ablation",
                    "model": "MF_TOPIC_REG",
                    "topic_model": "LDA",
                    "K": 20,
                    "lambda_topic": 0.05,
                    "RMSE": 3.0,
                    "NDCG@10": 0.6,
                },
            ]
        )

        summary = summarize_metrics(raw)

        self.assertEqual(summary.loc[0, "RMSE_mean"], 2.0)
        self.assertAlmostEqual(summary.loc[0, "NDCG@10_std"], 0.141421356, places=6)


if __name__ == "__main__":
    unittest.main()
