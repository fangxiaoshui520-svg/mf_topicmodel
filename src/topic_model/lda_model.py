"""Comment-level LDA via tomotopy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.topic_model.text_utils import select_train_reviews, tokenized_texts
from src.topic_model.topic_outputs import write_topic_outputs


def require_tomotopy():
    try:
        import tomotopy as tp
    except ImportError as exc:
        raise RuntimeError(
            "tomotopy is required for LDA. Install it with: python -m pip install tomotopy"
        ) from exc
    return tp


def train_lda_topic_matrix(
    token_lists: list[list[str]],
    num_topics: int,
    iterations: int = 200,
    seed: int = 42,
    top_words: int = 10,
) -> tuple[np.ndarray, dict[str, list[str]]]:
    tp = require_tomotopy()
    model = tp.LDAModel(k=num_topics, seed=seed)
    for tokens in token_lists:
        model.add_doc(tokens or ["empty"])
    for _ in range(max(1, iterations // 10)):
        model.train(10, workers=1)
    topic_matrix = np.array([doc.get_topic_dist() for doc in model.docs], dtype=float)
    words = {
        str(topic_idx): [word for word, _ in model.get_topic_words(topic_idx, top_n=top_words)]
        for topic_idx in range(num_topics)
    }
    return topic_matrix, words


def run_lda(
    reviews_path: str | Path,
    train_path: str | Path,
    item_mapping_path: str | Path,
    output_dir: str | Path,
    output_prefix: str = "lda",
    num_topics: int = 20,
    iterations: int = 200,
    seed: int = 42,
) -> dict[str, str]:
    reviews = pd.read_csv(reviews_path)
    train = pd.read_csv(train_path)
    item_mapping = pd.read_csv(item_mapping_path)
    train_reviews = select_train_reviews(reviews, train)
    token_lists, _ = tokenized_texts(train_reviews)
    topic_matrix, topic_words = train_lda_topic_matrix(
        token_lists=token_lists,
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
    parser = argparse.ArgumentParser(description="Train comment-level LDA with tomotopy.")
    parser.add_argument("--reviews-path", default="data/processed/reviews.csv")
    parser.add_argument("--train-path", default="data/processed/train.csv")
    parser.add_argument("--item-mapping-path", default="data/processed/item_mapping.csv")
    parser.add_argument("--output-dir", default="data/topic_features")
    parser.add_argument("--output-prefix", default="lda")
    parser.add_argument("--num-topics", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run_lda(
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
