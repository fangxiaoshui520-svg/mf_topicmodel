"""Shared topic model output helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def normalize_topic_matrix(topic_matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(topic_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("topic_matrix must be a 2D array")
    row_sums = matrix.sum(axis=1, keepdims=True)
    empty_rows = row_sums.squeeze() <= 0
    if np.any(empty_rows):
        matrix[empty_rows] = 1.0 / matrix.shape[1]
        row_sums = matrix.sum(axis=1, keepdims=True)
    return matrix / row_sums


def make_comment_topic_frame(review_ids: pd.Series, topic_matrix: np.ndarray) -> pd.DataFrame:
    normalized = normalize_topic_matrix(topic_matrix)
    columns = [f"topic_{idx}" for idx in range(normalized.shape[1])]
    frame = pd.DataFrame(normalized, columns=columns)
    frame.insert(0, "review_id", list(review_ids))
    return frame


def build_item_topic_matrix(
    train_reviews: pd.DataFrame,
    comment_topics: pd.DataFrame,
    num_items: int,
    num_topics: int,
) -> np.ndarray:
    topic_columns = [f"topic_{idx}" for idx in range(num_topics)]
    merged = train_reviews[["review_id", "item_idx"]].merge(comment_topics, on="review_id", how="inner")
    item_topics = np.full((num_items, num_topics), 1.0 / num_topics, dtype=float)
    if merged.empty:
        return item_topics
    grouped = merged.groupby("item_idx", sort=True)[topic_columns].mean()
    for item_idx, row in grouped.iterrows():
        item_topics[int(item_idx)] = row.to_numpy(dtype=float)
    return normalize_topic_matrix(item_topics)


def write_topic_outputs(
    output_dir: str | Path,
    prefix: str,
    train_reviews: pd.DataFrame,
    topic_matrix: np.ndarray,
    topic_words: dict[str, list[str]],
    num_items: int,
) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    comment_topics = make_comment_topic_frame(train_reviews["review_id"], topic_matrix)
    num_topics = topic_matrix.shape[1]
    item_topics = build_item_topic_matrix(train_reviews, comment_topics, num_items, num_topics)

    comment_path = output / f"{prefix}_comment_topic.csv"
    item_path = output / f"{prefix}_item_topic.npy"
    words_path = output / f"{prefix}_topic_words.json"
    comment_topics.to_csv(comment_path, index=False)
    np.save(item_path, item_topics)
    words_path.write_text(json.dumps(topic_words, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "comment_topic_path": str(comment_path),
        "item_topic_path": str(item_path),
        "topic_words_path": str(words_path),
    }
