"""Comment-level BTM via bitermplus sklearn-compatible API."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.topic_model.text_utils import select_train_reviews, tokenized_texts
from src.topic_model.topic_outputs import write_topic_outputs


def require_bitermplus():
    try:
        import bitermplus as btm
    except ImportError as exc:
        raise RuntimeError(
            "bitermplus is required for BTM. Install it with: python -m pip install bitermplus"
        ) from exc
    if not hasattr(btm, "BTMClassifier"):
        raise RuntimeError(
            "bitermplus.BTMClassifier is required; use a bitermplus version with the "
            "sklearn-compatible API."
        )
    return btm


def train_btm_topic_matrix(
    texts: list[str],
    num_topics: int,
    iterations: int = 200,
    seed: int = 42,
    top_words: int = 10,
) -> tuple[np.ndarray, dict[str, list[str]]]:
    btm = require_bitermplus()
    cleaned = [text if text.strip() else "empty" for text in texts]
    model = btm.BTMClassifier(
        n_topics=num_topics,
        max_iter=iterations,
        random_state=seed,
        vectorizer_params={"min_df": 1, "token_pattern": r"(?u)\b[a-zA-Z][a-zA-Z']+\b"},
    )
    topic_matrix = np.asarray(model.fit_transform(cleaned), dtype=float)
    raw_words = model.get_topic_words(n_words=top_words)
    words = {}
    for topic_idx in range(num_topics):
        entries = raw_words[topic_idx]
        words[str(topic_idx)] = [
            entry[0] if isinstance(entry, tuple) else str(entry)
            for entry in entries
        ]
    return topic_matrix, words


def run_btm(
    reviews_path: str | Path,
    train_path: str | Path,
    item_mapping_path: str | Path,
    output_dir: str | Path,
    output_prefix: str = "btm",
    num_topics: int = 20,
    iterations: int = 200,
    seed: int = 42,
) -> dict[str, str]:
    reviews = pd.read_csv(reviews_path)
    train = pd.read_csv(train_path)
    item_mapping = pd.read_csv(item_mapping_path)
    train_reviews = select_train_reviews(reviews, train)
    _, texts = tokenized_texts(train_reviews)
    topic_matrix, topic_words = train_btm_topic_matrix(
        texts=texts,
        num_topics=num_topics,
        iterations=iterations,
        seed=seed,
    )
    return write_topic_outputs(
        output_dir=output_dir,
        prefix=output_prefix,
        train_reviews=train_reviews,
        topic_matrix=topic_matrix,
        topic_words=topic_words,
        num_items=len(item_mapping),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train comment-level BTM with bitermplus.BTMClassifier."
    )
    parser.add_argument("--reviews-path", default="data/processed/reviews.csv")
    parser.add_argument("--train-path", default="data/processed/train.csv")
    parser.add_argument("--item-mapping-path", default="data/processed/item_mapping.csv")
    parser.add_argument("--output-dir", default="data/topic_features")
    parser.add_argument("--output-prefix", default="btm")
    parser.add_argument("--num-topics", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run_btm(
        reviews_path=args.reviews_path,
        train_path=args.train_path,
        item_mapping_path=args.item_mapping_path,
        output_dir=args.output_dir,
        output_prefix=args.output_prefix,
        num_topics=args.num_topics,
        iterations=args.iterations,
        seed=args.seed,
    )
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
