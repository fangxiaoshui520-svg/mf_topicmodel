"""Automatic quality metrics for LDA/BTM topic artifacts."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.topic_model.text_utils import select_train_reviews, tokenized_texts


TOPIC_FILE_RE = re.compile(r"^(lda|btm)_k(\d+)_seed(\d+)_topic_words\.json$")


def parse_topic_artifact_name(path: str | Path) -> tuple[str, int, int]:
    match = TOPIC_FILE_RE.match(Path(path).name)
    if not match:
        raise ValueError(f"unexpected topic words filename: {Path(path).name}")
    topic_model, topic_count, seed = match.groups()
    return topic_model.upper(), int(topic_count), int(seed)


def build_document_frequency(token_lists: list[list[str]]) -> tuple[Counter[str], Counter[tuple[str, str]]]:
    doc_freq: Counter[str] = Counter()
    pair_doc_freq: Counter[tuple[str, str]] = Counter()
    for tokens in token_lists:
        unique_tokens = sorted(set(tokens))
        doc_freq.update(unique_tokens)
        pair_doc_freq.update(combinations(unique_tokens, 2))
    return doc_freq, pair_doc_freq


def compute_umass_coherence(
    topic_words: list[str],
    doc_freq: Counter[str],
    pair_doc_freq: Counter[tuple[str, str]],
) -> float:
    words = [word for word in topic_words if word]
    if len(words) < 2:
        return 0.0
    score = 0.0
    for i in range(1, len(words)):
        for j in range(i):
            pair = tuple(sorted((words[i], words[j])))
            numerator = pair_doc_freq.get(pair, 0) + 1
            denominator = max(1, doc_freq.get(words[j], 0))
            score += math.log(numerator / denominator)
    return float(score)


def compute_topic_diversity(topic_word_lists: list[list[str]], top_n: int) -> float:
    if not topic_word_lists or top_n <= 0:
        return 0.0
    words = [word for topic_words in topic_word_lists for word in topic_words[:top_n]]
    return len(set(words)) / max(1, len(topic_word_lists) * top_n)


def compute_unique_top_word_ratio(topic_word_lists: list[list[str]], top_n: int) -> float:
    words = [word for topic_words in topic_word_lists for word in topic_words[:top_n]]
    return len(set(words)) / max(1, len(words))


def compute_pairwise_jaccard(topic_word_lists: list[list[str]]) -> float:
    topic_sets = [set(topic_words) for topic_words in topic_word_lists]
    if len(topic_sets) < 2:
        return 0.0
    similarities: list[float] = []
    for left, right in combinations(topic_sets, 2):
        union = left | right
        similarities.append(len(left & right) / len(union) if union else 1.0)
    return float(np.mean(similarities)) if similarities else 0.0


def count_empty_or_duplicate_topics(topic_word_lists: list[list[str]]) -> int:
    seen: set[tuple[str, ...]] = set()
    count = 0
    for topic_words in topic_word_lists:
        key = tuple(topic_words)
        if not key or key in seen:
            count += 1
        seen.add(key)
    return count


def load_topic_word_lists(topic_words_path: str | Path, top_n: int = 10) -> list[list[str]]:
    raw = json.loads(Path(topic_words_path).read_text(encoding="utf-8"))
    return [
        [str(word) for word in raw[str(topic_idx)][:top_n]]
        for topic_idx in sorted((int(key) for key in raw.keys()))
    ]


def evaluate_topic_artifact(
    topic_words_path: str | Path,
    token_lists: list[list[str]],
    top_n: int = 10,
) -> dict:
    topic_model, topic_count, seed = parse_topic_artifact_name(topic_words_path)
    topic_word_lists = load_topic_word_lists(topic_words_path, top_n=top_n)
    doc_freq, pair_doc_freq = build_document_frequency(token_lists)
    coherence_values = [
        compute_umass_coherence(topic_words, doc_freq, pair_doc_freq)
        for topic_words in topic_word_lists
    ]
    return {
        "topic_model": topic_model,
        "K": topic_count,
        "seed": seed,
        "top_n": top_n,
        "coherence_umass_mean": float(np.mean(coherence_values)) if coherence_values else 0.0,
        "coherence_umass_std": float(np.std(coherence_values, ddof=1)) if len(coherence_values) > 1 else 0.0,
        "topic_diversity": compute_topic_diversity(topic_word_lists, top_n=top_n),
        "unique_top_word_ratio": compute_unique_top_word_ratio(topic_word_lists, top_n=top_n),
        "mean_pairwise_jaccard": compute_pairwise_jaccard(topic_word_lists),
        "empty_or_duplicate_topic_count": count_empty_or_duplicate_topics(topic_word_lists),
        "topic_words_path": str(topic_words_path),
    }


def summarize_topic_quality(raw: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "coherence_umass_mean",
        "coherence_umass_std",
        "topic_diversity",
        "unique_top_word_ratio",
        "mean_pairwise_jaccard",
        "empty_or_duplicate_topic_count",
    ]
    rows: list[dict] = []
    for (topic_model, topic_count), group in raw.groupby(["topic_model", "K"], sort=True):
        row = {"topic_model": topic_model, "K": int(topic_count), "seed_count": int(len(group))}
        for column in metric_columns:
            values = group[column].to_numpy(dtype=float)
            if column == "coherence_umass_std":
                row["coherence_umass_topic_std_mean"] = float(np.mean(values))
                continue
            row[column] = float(np.mean(values))
            row[f"{column}_seed_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_topic_directory(
    topic_dir: str | Path,
    reviews_path: str | Path,
    train_path: str | Path,
    output_path: str | Path,
    top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    reviews = pd.read_csv(reviews_path)
    train = pd.read_csv(train_path)
    train_reviews = select_train_reviews(reviews, train)
    token_lists, _ = tokenized_texts(train_reviews)

    topic_paths = sorted(Path(topic_dir).glob("*_topic_words.json"))
    rows = [
        evaluate_topic_artifact(topic_words_path=topic_path, token_lists=token_lists, top_n=top_n)
        for topic_path in topic_paths
        if TOPIC_FILE_RE.match(topic_path.name)
    ]
    raw = pd.DataFrame(rows)
    summary = summarize_topic_quality(raw) if not raw.empty else pd.DataFrame()

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(output, index=False)
    summary.to_csv(output.with_name(f"{output.stem}_summary{output.suffix}"), index=False)
    return raw, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LDA/BTM topic quality metrics.")
    parser.add_argument("--topic-dir", default="data/topic_features/grid")
    parser.add_argument("--reviews-path", default="data/processed/reviews.csv")
    parser.add_argument("--train-path", default="data/processed/train.csv")
    parser.add_argument("--output", default="results/topic_quality.csv")
    parser.add_argument("--top-n", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw, summary = evaluate_topic_directory(
        topic_dir=args.topic_dir,
        reviews_path=args.reviews_path,
        train_path=args.train_path,
        output_path=args.output,
        top_n=args.top_n,
    )
    print(f"topic_artifacts: {len(raw)}")
    if not summary.empty:
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
