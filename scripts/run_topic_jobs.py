"""Run topic model jobs listed in results/topic_jobs.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.topic_model.btm_model import run_btm
from src.topic_model.lda_model import run_lda


def run_topic_job(row: pd.Series, iterations: int, force: bool = False) -> dict[str, str] | None:
    item_topic_path = Path(str(row["item_topic_path"]))
    if item_topic_path.exists() and not force:
        print(f"skip existing topic job: {row['topic_model']} K={row['K']} seed={row['seed']}")
        return None

    kwargs = {
        "reviews_path": "data/processed/reviews.csv",
        "train_path": "data/processed/train.csv",
        "item_mapping_path": "data/processed/item_mapping.csv",
        "output_dir": row["output_dir"],
        "output_prefix": row["output_prefix"],
        "num_topics": int(row["K"]),
        "iterations": iterations,
        "seed": int(row["seed"]),
    }
    if row["topic_model"] == "LDA":
        return run_lda(**kwargs)
    if row["topic_model"] == "BTM":
        return run_btm(**kwargs)
    raise ValueError(f"Unknown topic model: {row['topic_model']}")


def run_topic_jobs(
    manifest_path: str | Path,
    iterations: int = 200,
    force: bool = False,
    topic_model: str | None = None,
) -> None:
    jobs = pd.read_csv(manifest_path)
    if topic_model:
        jobs = jobs[jobs["topic_model"] == topic_model]
    for _, row in jobs.iterrows():
        outputs = run_topic_job(row, iterations=iterations, force=force)
        if outputs:
            print(outputs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run generated topic model jobs.")
    parser.add_argument("--jobs", default="results/topic_jobs.csv")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--topic-model", choices=["LDA", "BTM"])
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_topic_jobs(args.jobs, iterations=args.iterations, force=args.force, topic_model=args.topic_model)


if __name__ == "__main__":
    main()
