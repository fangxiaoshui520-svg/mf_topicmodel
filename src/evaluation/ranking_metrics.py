"""Top-K ranking metrics for warm-start explicit-feedback evaluation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def evaluate_topk(
    model,
    train: pd.DataFrame,
    test: pd.DataFrame,
    num_items: int,
    k: int = 10,
    num_negative: int | str = 20,
    positive_threshold: float = 4.0,
) -> dict[str, float]:
    train_by_user = train.groupby("user_idx")["item_idx"].apply(set).to_dict()
    precision_values: list[float] = []
    recall_values: list[float] = []
    hit_values: list[float] = []
    ndcg_values: list[float] = []
    all_items = set(range(num_items))

    positives = test[test["rating"] >= positive_threshold]
    for user_idx, group in positives.groupby("user_idx"):
        positive_items = set(group["item_idx"].astype(int))
        seen_items = train_by_user.get(user_idx, set())
        negative_items = sorted(all_items - seen_items - positive_items)
        if isinstance(num_negative, int):
            negative_items = negative_items[:num_negative]
        candidates = sorted(positive_items) + negative_items
        if not candidates:
            continue
        scores = [(item_idx, model.predict(int(user_idx), int(item_idx))) for item_idx in candidates]
        ranked = [item_idx for item_idx, _ in sorted(scores, key=lambda pair: pair[1], reverse=True)]
        top_items = ranked[:k]
        hits = [1 if item_idx in positive_items else 0 for item_idx in top_items]
        hit_count = sum(hits)
        precision_values.append(hit_count / max(1, k))
        recall_values.append(hit_count / max(1, len(positive_items)))
        hit_values.append(1.0 if hit_count > 0 else 0.0)
        dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
        ideal_hits = [1] * min(len(positive_items), k)
        idcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(ideal_hits))
        ndcg_values.append(dcg / idcg if idcg else 0.0)

    return {
        "Precision@10": float(np.mean(precision_values)) if precision_values else 0.0,
        "Recall@10": float(np.mean(recall_values)) if recall_values else 0.0,
        "HR@10": float(np.mean(hit_values)) if hit_values else 0.0,
        "NDCG@10": float(np.mean(ndcg_values)) if ndcg_values else 0.0,
    }
