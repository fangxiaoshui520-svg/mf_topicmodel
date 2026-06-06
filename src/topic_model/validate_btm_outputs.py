"""Validate BTM artifacts returned from Colab before local MF+BTM training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def assert_probability_rows(name: str, matrix: np.ndarray, tolerance: float) -> None:
    row_sums = np.asarray(matrix, dtype=float).sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=tolerance):
        raise ValueError(
            f"{name} rows must sum to 1 within {tolerance}; "
            f"observed min={row_sums.min()} max={row_sums.max()}"
        )


def validate_btm_outputs(
    processed_dir: str | Path = "data/processed",
    topic_dir: str | Path = "data/topic_features",
    num_topics: int = 20,
    tolerance: float = 1e-6,
) -> dict:
    processed = Path(processed_dir)
    topics = Path(topic_dir)
    train = pd.read_csv(processed / "train.csv")
    item_mapping = pd.read_csv(processed / "item_mapping.csv")
    comment_topics = pd.read_csv(topics / "btm_comment_topic.csv")
    item_topics = np.load(topics / "btm_item_topic.npy")
    topic_words = json.loads((topics / "btm_topic_words.json").read_text(encoding="utf-8"))

    topic_columns = [f"topic_{idx}" for idx in range(num_topics)]
    missing_columns = [column for column in ["review_id", *topic_columns] if column not in comment_topics.columns]
    if missing_columns:
        raise ValueError(f"btm_comment_topic.csv missing columns: {missing_columns}")

    train_review_ids = set(train["review_id"].astype(int))
    comment_review_ids = set(comment_topics["review_id"].astype(int))
    if comment_review_ids != train_review_ids:
        extra = sorted(comment_review_ids - train_review_ids)[:10]
        missing = sorted(train_review_ids - comment_review_ids)[:10]
        raise ValueError(
            "btm_comment_topic.csv must contain exactly train review_id values; "
            f"extra={extra}, missing={missing}"
        )

    expected_item_shape = (len(item_mapping), num_topics)
    if tuple(item_topics.shape) != expected_item_shape:
        raise ValueError(
            f"Unexpected item topic shape: {tuple(item_topics.shape)}, "
            f"expected item topic shape {expected_item_shape}"
        )

    assert_probability_rows(
        "btm_comment_topic.csv",
        comment_topics[topic_columns].to_numpy(dtype=float),
        tolerance,
    )
    assert_probability_rows("btm_item_topic.npy", item_topics, tolerance)

    expected_topic_keys = {str(idx) for idx in range(num_topics)}
    if set(topic_words) != expected_topic_keys:
        raise ValueError("btm_topic_words.json must contain keys 0..num_topics-1")

    return {
        "train_review_count": int(len(train)),
        "comment_topic_shape": [int(value) for value in comment_topics.shape],
        "item_topic_shape": [int(value) for value in item_topics.shape],
        "num_topic_word_lists": int(len(topic_words)),
        "comment_row_sum_min": float(comment_topics[topic_columns].sum(axis=1).min()),
        "comment_row_sum_max": float(comment_topics[topic_columns].sum(axis=1).max()),
        "item_row_sum_min": float(item_topics.sum(axis=1).min()),
        "item_row_sum_max": float(item_topics.sum(axis=1).max()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Colab-generated BTM topic artifacts.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--topic-dir", default="data/topic_features")
    parser.add_argument("--num-topics", type=int, default=20)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = validate_btm_outputs(
        processed_dir=args.processed_dir,
        topic_dir=args.topic_dir,
        num_topics=args.num_topics,
        tolerance=args.tolerance,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
