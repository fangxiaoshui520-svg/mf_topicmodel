"""Run recommender experiments listed in results/experiment_manifest.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.recommender.train import run_training


def run_manifest(
    manifest_path: str | Path,
    experiment_type: str | None = None,
    topic_model: str | None = None,
    limit: int | None = None,
) -> None:
    manifest = pd.read_csv(manifest_path)
    if experiment_type:
        manifest = manifest[manifest["experiment_type"] == experiment_type]
    if topic_model:
        manifest = manifest[manifest["topic_model"].fillna("") == topic_model]
    if limit is not None:
        manifest = manifest.head(limit)

    for _, row in manifest.iterrows():
        print(f"run {row['experiment_id']}")
        run_training(row["config_path"], row["output_path"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run generated recommender experiments.")
    parser.add_argument("--manifest", default="results/experiment_manifest.csv")
    parser.add_argument("--experiment-type", choices=["ablation", "sensitivity", "mf_baseline"])
    parser.add_argument("--topic-model", choices=["LDA", "BTM"])
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_manifest(args.manifest, experiment_type=args.experiment_type, topic_model=args.topic_model, limit=args.limit)


if __name__ == "__main__":
    main()
