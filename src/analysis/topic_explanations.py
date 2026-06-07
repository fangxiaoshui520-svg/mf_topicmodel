"""Generate topic-based recommendation explanation cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.ranking_metrics import build_candidate_items
from src.recommender.train import build_model
from src.utils.config import load_config


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 0:
        return 0.0
    value = float(np.dot(left, right) / denominator)
    if np.isclose(value, 1.0):
        return 1.0
    return value


def load_topic_words_for_config(config_path: str | Path) -> dict[str, list[str]]:
    config = load_config(config_path)
    dataset = config.get("dataset", {})
    if "topic_words_path" in dataset:
        words_path = Path(dataset["topic_words_path"])
    else:
        topic_path = Path(dataset["topic_path"])
        words_path = topic_path.with_name(topic_path.name.replace("_item_topic.npy", "_topic_words.json"))
    if not words_path.exists() and not words_path.is_absolute():
        candidate = Path(config_path).parent / words_path
        if candidate.exists():
            words_path = candidate
    raw = json.loads(words_path.read_text(encoding="utf-8"))
    return {str(key): [str(word) for word in value] for key, value in raw.items()}


def build_user_topic_profiles(train: pd.DataFrame, item_topics: np.ndarray) -> dict[int, np.ndarray]:
    profiles: dict[int, np.ndarray] = {}
    for user_idx, group in train.groupby("user_idx"):
        item_indices = group["item_idx"].to_numpy(dtype=int)
        weights = group["rating"].to_numpy(dtype=float) / 5.0
        if weights.sum() <= 0:
            weights = np.ones(len(group), dtype=float)
        topic_matrix = item_topics[item_indices]
        profiles[int(user_idx)] = np.average(topic_matrix, axis=0, weights=weights)
    return profiles


def rank_user_candidates(
    model,
    train: pd.DataFrame,
    test: pd.DataFrame,
    num_items: int,
    user_idx: int,
    top_items: int = 10,
    positive_threshold: float = 4.0,
) -> list[tuple[int, float, bool, float, int | None]]:
    train_by_user = train.groupby("user_idx")["item_idx"].apply(set).to_dict()
    user_test = test[test["user_idx"] == user_idx]
    positive_group = user_test[user_test["rating"] >= positive_threshold]
    positive_items = set(positive_group["item_idx"].astype(int))
    if not positive_items:
        return []
    rating_by_item = {
        int(row.item_idx): float(row.rating)
        for row in positive_group.itertuples()
    }
    review_by_item = {
        int(row.item_idx): int(row.review_id)
        for row in user_test.itertuples()
        if hasattr(row, "review_id")
    }
    candidates = build_candidate_items(
        user_idx=user_idx,
        positive_items=positive_items,
        train_by_user=train_by_user,
        num_items=num_items,
        num_negative="all",
    )
    scored = [
        (
            int(item_idx),
            float(model.predict(int(user_idx), int(item_idx))),
            int(item_idx) in positive_items,
            rating_by_item.get(int(item_idx), 0.0),
            review_by_item.get(int(item_idx)),
        )
        for item_idx in candidates
    ]
    return sorted(scored, key=lambda row: row[1], reverse=True)[:top_items]


def topic_label(topic_idx: int, topic_words: dict[str, list[str]], max_words: int = 5) -> str:
    return ", ".join(topic_words.get(str(topic_idx), [])[:max_words])


def format_top_topics(vector: np.ndarray, topic_words: dict[str, list[str]], top_n: int = 3) -> str:
    topic_indices = np.argsort(np.asarray(vector, dtype=float))[::-1][:top_n]
    return " | ".join(
        f"topic_{int(topic_idx)}({float(vector[int(topic_idx)]):.3f}): {topic_label(int(topic_idx), topic_words)}"
        for topic_idx in topic_indices
    )


def first_excerpt(texts: list[str], max_chars: int = 180) -> str:
    joined = " / ".join(str(text).replace("\n", " ").strip() for text in texts if str(text).strip())
    if len(joined) <= max_chars:
        return joined
    return joined[: max_chars - 3] + "..."


def user_history_excerpt(train: pd.DataFrame, reviews: pd.DataFrame, user_idx: int) -> str:
    if "review_id" not in train.columns or "review_id" not in reviews.columns:
        return ""
    high_rating = train[(train["user_idx"] == user_idx) & (train["rating"] >= 4.0)]
    merged = high_rating[["review_id", "rating"]].merge(reviews[["review_id", "review_text"]], on="review_id", how="inner")
    merged = merged.sort_values("rating", ascending=False).head(2)
    return first_excerpt(merged["review_text"].fillna("").tolist())


def review_excerpt(reviews: pd.DataFrame, review_id: int | None) -> str:
    if review_id is None or "review_id" not in reviews.columns:
        return ""
    matched = reviews[reviews["review_id"] == review_id]
    if matched.empty:
        return ""
    return first_excerpt([matched.iloc[0]["review_text"]])


def id_lookup(mapping: pd.DataFrame | None, index_column: str, id_column: str, idx: int) -> str:
    if mapping is None or index_column not in mapping.columns or id_column not in mapping.columns:
        return str(idx)
    matched = mapping[mapping[index_column] == idx]
    if matched.empty:
        return str(idx)
    return str(matched.iloc[0][id_column])


def build_explanation_rows(
    model,
    train: pd.DataFrame,
    test: pd.DataFrame,
    reviews: pd.DataFrame,
    item_topics: np.ndarray,
    topic_words: dict[str, list[str]],
    num_items: int,
    top_users: int = 10,
    top_items: int = 5,
    positive_threshold: float = 4.0,
    user_mapping: pd.DataFrame | None = None,
    item_mapping: pd.DataFrame | None = None,
    include_misses: bool = False,
    topic_model: str = "",
) -> list[dict]:
    user_profiles = build_user_topic_profiles(train, item_topics)
    positive_users = (
        test[test["rating"] >= positive_threshold]["user_idx"]
        .drop_duplicates()
        .astype(int)
        .head(top_users)
        .tolist()
    )
    rows: list[dict] = []
    for user_idx in positive_users:
        if user_idx not in user_profiles:
            continue
        user_profile = user_profiles[user_idx]
        ranked = rank_user_candidates(
            model=model,
            train=train,
            test=test,
            num_items=num_items,
            user_idx=user_idx,
            top_items=top_items,
            positive_threshold=positive_threshold,
        )
        for rank, (item_idx, predicted_score, hit_positive, rating, review_id) in enumerate(ranked, start=1):
            if not include_misses and not hit_positive:
                continue
            item_topic = item_topics[item_idx]
            shared = user_profile * item_topic
            dominant_topic = int(np.argmax(shared))
            words = topic_label(dominant_topic, topic_words)
            similarity = cosine_similarity(user_profile, item_topic)
            rows.append(
                {
                    "topic_model": topic_model,
                    "user_idx": user_idx,
                    "user_id": id_lookup(user_mapping, "user_idx", "user_id", user_idx),
                    "item_idx": item_idx,
                    "item_id": id_lookup(item_mapping, "item_idx", "item_id", item_idx),
                    "rank": rank,
                    "hit_positive": bool(hit_positive),
                    "rating_in_test": rating,
                    "predicted_score": predicted_score,
                    "topic_similarity": similarity,
                    "dominant_shared_topic": dominant_topic,
                    "topic_words": words,
                    "user_top_topics": format_top_topics(user_profile, topic_words),
                    "item_top_topics": format_top_topics(item_topic, topic_words),
                    "user_history_review_excerpt": user_history_excerpt(train, reviews, user_idx),
                    "test_review_excerpt": review_excerpt(reviews, review_id),
                    "explanation_text": (
                        f"推荐该商品的主要原因是：用户历史高分评论集中体现出对「{words}」相关主题的偏好，"
                        f"而该商品评论也主要落在相同主题上；用户主题画像与商品主题向量的余弦相似度为 {similarity:.3f}。"
                    ),
                }
            )
    return sorted(rows, key=lambda row: (not row["hit_positive"], -row["predicted_score"], -row["topic_similarity"]))


def choose_representative_cases(rows: list[dict], max_cases: int = 5) -> list[dict]:
    hits = sorted([row for row in rows if row["hit_positive"]], key=lambda row: row["topic_similarity"], reverse=True)
    misses = sorted([row for row in rows if not row["hit_positive"]], key=lambda row: row["topic_similarity"])
    selected: list[dict] = []
    selected.extend(hits[:2])
    remaining_hits = [row for row in hits if row not in selected]
    if remaining_hits:
        median_similarity = float(np.median([row["topic_similarity"] for row in remaining_hits]))
        selected.extend(sorted(remaining_hits, key=lambda row: abs(row["topic_similarity"] - median_similarity))[:2])
    selected.extend(misses[:1])
    for row in hits + misses:
        if len(selected) >= max_cases:
            break
        if row not in selected:
            selected.append(row)
    return selected[:max_cases]


def markdown_section(topic_model: str, rows: list[dict]) -> str:
    lines = [f"<!-- BEGIN {topic_model} -->", f"## {topic_model} Topic Explanation Cases", ""]
    for idx, row in enumerate(rows, start=1):
        lines.extend(
            [
                f"### Case {idx}: user {row['user_id']} -> item {row['item_id']}",
                "",
                f"- Hit positive: {row['hit_positive']}",
                f"- Predicted score: {row['predicted_score']:.4f}",
                f"- Test rating: {row['rating_in_test']}",
                f"- Topic similarity: {row['topic_similarity']:.4f}",
                f"- Shared topic: topic_{row['dominant_shared_topic']} ({row['topic_words']})",
                f"- User history excerpt: {row['user_history_review_excerpt']}",
                f"- Test review excerpt: {row['test_review_excerpt']}",
                f"- Explanation: {row['explanation_text']}",
                "",
            ]
        )
    lines.append(f"<!-- END {topic_model} -->")
    return "\n".join(lines) + "\n"


def write_markdown_cases(rows: list[dict], output_path: str | Path, topic_model: str = "") -> None:
    if not rows:
        return
    model_label = topic_model or str(rows[0].get("topic_model", "MODEL") or "MODEL")
    section = markdown_section(model_label, choose_representative_cases(rows))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        text = path.read_text(encoding="utf-8")
        begin = f"<!-- BEGIN {model_label} -->"
        end = f"<!-- END {model_label} -->"
        if begin in text and end in text:
            prefix = text.split(begin)[0]
            suffix = text.split(end, 1)[1]
            path.write_text(prefix + section + suffix.lstrip("\n"), encoding="utf-8")
            return
        path.write_text(text.rstrip() + "\n\n" + section, encoding="utf-8")
        return
    path.write_text("# Topic Explanation Cases\n\n" + section, encoding="utf-8")


def generate_topic_explanations(
    config_path: str | Path,
    output_path: str | Path,
    top_users: int = 10,
    top_items: int = 5,
    cases_output: str | Path = "results/topic_explanation_cases.md",
) -> pd.DataFrame:
    config = load_config(config_path)
    dataset = config["dataset"]
    train = pd.read_csv(dataset["train_path"])
    test = pd.read_csv(dataset["test_path"])
    reviews = pd.read_csv(dataset.get("reviews_path", "data/processed/reviews.csv"))
    item_mapping = pd.read_csv(dataset.get("item_mapping_path", "data/processed/item_mapping.csv"))
    user_mapping_path = dataset.get("user_mapping_path", "data/processed/user_mapping.csv")
    user_mapping = pd.read_csv(user_mapping_path) if Path(user_mapping_path).exists() else None
    item_topics = np.load(dataset["topic_path"])
    topic_words = load_topic_words_for_config(config_path)
    num_users = int(max(train["user_idx"].max(), test["user_idx"].max()) + 1)
    num_items = int(item_topics.shape[0])

    model = build_model(config, item_topics=item_topics)
    model.fit(train, num_users=num_users, num_items=num_items)
    positive_threshold = float(config.get("evaluation", {}).get("positive_threshold", 4.0))
    topic_model = str(config.get("topic_model", ""))
    rows = build_explanation_rows(
        model=model,
        train=train,
        test=test,
        reviews=reviews,
        item_topics=item_topics,
        topic_words=topic_words,
        num_items=num_items,
        top_users=top_users,
        top_items=top_items,
        positive_threshold=positive_threshold,
        user_mapping=user_mapping,
        item_mapping=item_mapping,
        include_misses=False,
        topic_model=topic_model,
    )
    all_case_rows = build_explanation_rows(
        model=model,
        train=train,
        test=test,
        reviews=reviews,
        item_topics=item_topics,
        topic_words=topic_words,
        num_items=num_items,
        top_users=top_users,
        top_items=top_items,
        positive_threshold=positive_threshold,
        user_mapping=user_mapping,
        item_mapping=item_mapping,
        include_misses=True,
        topic_model=topic_model,
    )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False)
    write_markdown_cases(all_case_rows, cases_output, topic_model=topic_model)
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate topic-based recommendation explanations.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-users", type=int, default=10)
    parser.add_argument("--top-items", type=int, default=5)
    parser.add_argument("--cases-output", default="results/topic_explanation_cases.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = generate_topic_explanations(
        config_path=args.config,
        output_path=args.output,
        top_users=args.top_users,
        top_items=args.top_items,
        cases_output=args.cases_output,
    )
    print(f"explanation_rows: {len(rows)}")
    if not rows.empty:
        print(rows[["user_id", "item_id", "predicted_score", "topic_similarity", "topic_words"]].head().to_string(index=False))


if __name__ == "__main__":
    main()
