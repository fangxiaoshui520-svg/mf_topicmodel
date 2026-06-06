"""Data preparation for comment-level topic modeling.

The raw review text is never concatenated at item level. Each Amazon review
stays as one comment-level sample. Item-level topic vectors are produced later
by averaging comment topic probabilities, not by aggregating text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


OUTPUT_COLUMNS = [
    "review_id",
    "user_id",
    "item_id",
    "user_idx",
    "item_idx",
    "rating",
    "timestamp",
    "review_text",
]


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def map_review_record(record: dict[str, Any]) -> dict[str, Any]:
    summary = normalize_text(record.get("summary"))
    review_text = normalize_text(record.get("reviewText"))
    merged_comment = " ".join(part for part in [summary, review_text] if part)
    return {
        "user_id": str(record["reviewerID"]),
        "item_id": str(record["asin"]),
        "rating": float(record["overall"]),
        "timestamp": int(record.get("unixReviewTime") or 0),
        "review_text": merged_comment,
    }


def load_reviews(raw_path: str | Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with Path(raw_path).open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = map_review_record(json.loads(line))
            if row["review_text"]:
                rows.append(row)
    return pd.DataFrame(rows)


def apply_k_core(
    reviews: pd.DataFrame,
    min_user_interactions: int = 5,
    min_item_interactions: int = 5,
) -> pd.DataFrame:
    filtered = reviews.copy()
    while True:
        before = len(filtered)
        user_counts = filtered["user_id"].value_counts()
        item_counts = filtered["item_id"].value_counts()
        filtered = filtered[
            filtered["user_id"].map(user_counts).ge(min_user_interactions)
            & filtered["item_id"].map(item_counts).ge(min_item_interactions)
        ].copy()
        if len(filtered) == before:
            return filtered.reset_index(drop=True)


def encode_ids(reviews: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    encoded = reviews.sort_values(["user_id", "timestamp", "item_id"]).reset_index(drop=True)
    user_ids = sorted(encoded["user_id"].unique())
    item_ids = sorted(encoded["item_id"].unique())
    user_map = {value: idx for idx, value in enumerate(user_ids)}
    item_map = {value: idx for idx, value in enumerate(item_ids)}

    encoded["user_idx"] = encoded["user_id"].map(user_map).astype(int)
    encoded["item_idx"] = encoded["item_id"].map(item_map).astype(int)
    encoded["review_id"] = range(len(encoded))
    encoded = encoded[OUTPUT_COLUMNS]

    user_mapping = pd.DataFrame(
        [{"user_idx": idx, "user_id": value} for value, idx in user_map.items()]
    )
    item_mapping = pd.DataFrame(
        [{"item_idx": idx, "item_id": value} for value, idx in item_map.items()]
    )
    return encoded, user_mapping, item_mapping


def build_comment_topics_to_item_topics(
    reviews: pd.DataFrame,
    comment_topics: pd.DataFrame,
) -> pd.DataFrame:
    topic_columns = [column for column in comment_topics.columns if column.startswith("topic_")]
    if not topic_columns:
        raise ValueError("comment_topics must contain topic_* columns")
    merged = reviews[["review_id", "item_idx"]].merge(comment_topics, on="review_id", how="inner")
    item_topics = merged.groupby("item_idx", sort=True)[topic_columns].mean()
    return item_topics


def write_preprocessed_data(
    raw_path: str | Path,
    output_dir: str | Path,
    min_user_interactions: int = 5,
    min_item_interactions: int = 5,
) -> dict[str, int]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    loaded = load_reviews(raw_path)
    filtered = apply_k_core(loaded, min_user_interactions, min_item_interactions)
    encoded, user_mapping, item_mapping = encode_ids(filtered)

    ratings = encoded[["review_id", "user_idx", "item_idx", "rating", "timestamp"]]
    reviews = encoded[
        ["review_id", "user_idx", "item_idx", "rating", "timestamp", "review_text"]
    ]
    item_topic_index = (
        reviews.groupby("item_idx", sort=True)
        .size()
        .reset_index(name="comment_count")
    )

    ratings.to_csv(output / "ratings.csv", index=False)
    reviews.to_csv(output / "reviews.csv", index=False)
    item_topic_index.to_csv(output / "item_topic_index.csv", index=False)
    user_mapping.to_csv(output / "user_mapping.csv", index=False)
    item_mapping.to_csv(output / "item_mapping.csv", index=False)

    stats = {
        "raw_rows_with_text": int(len(loaded)),
        "filtered_rows": int(len(encoded)),
        "num_users": int(encoded["user_idx"].nunique()),
        "num_items": int(encoded["item_idx"].nunique()),
        "min_user_interactions": int(min_user_interactions),
        "min_item_interactions": int(min_item_interactions),
        "text_policy": "comment_level_no_item_text_aggregation",
        "item_theta_policy": "mean_of_comment_topic_probabilities",
    }
    (output / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare review data without item text aggregation.")
    parser.add_argument("--raw-path", default="data/raw/reviews.json")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--min-user-interactions", type=int, default=5)
    parser.add_argument("--min-item-interactions", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = write_preprocessed_data(
        raw_path=args.raw_path,
        output_dir=args.output_dir,
        min_user_interactions=args.min_user_interactions,
        min_item_interactions=args.min_item_interactions,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
