"""Link topic quality metrics with downstream recommendation performance."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def spearman_correlation(left: pd.Series, right: pd.Series) -> float:
    if len(left) < 2 or len(right) < 2:
        return 0.0
    value = left.rank().corr(right.rank())
    return 0.0 if pd.isna(value) else float(value)


def build_quality_recommendation_link(quality: pd.DataFrame, recommendation: pd.DataFrame) -> pd.DataFrame:
    required_quality = {"topic_model", "K", "coherence_umass_mean", "topic_diversity"}
    required_recommendation = {"topic_model", "K", "lambda_topic", "NDCG@10_mean", "RMSE_mean"}
    missing_quality = required_quality - set(quality.columns)
    missing_recommendation = required_recommendation - set(recommendation.columns)
    if missing_quality:
        raise ValueError(f"quality is missing columns: {sorted(missing_quality)}")
    if missing_recommendation:
        raise ValueError(f"recommendation is missing columns: {sorted(missing_recommendation)}")

    rec = recommendation[recommendation["topic_model"].fillna("").astype(str) != ""].copy()
    rec = rec.sort_values(["topic_model", "K", "NDCG@10_mean"], ascending=[True, True, False])
    best = rec.groupby(["topic_model", "K"], as_index=False, dropna=False).head(1)
    best = best.rename(
        columns={
            "lambda_topic": "best_lambda_topic",
            "NDCG@10_mean": "best_ndcg_mean",
            "RMSE_mean": "best_rmse_mean",
        }
    )
    linked = quality.merge(
        best[["topic_model", "K", "best_lambda_topic", "best_ndcg_mean", "best_rmse_mean"]],
        on=["topic_model", "K"],
        how="inner",
    )
    linked["spearman_coherence_ndcg"] = spearman_correlation(
        linked["coherence_umass_mean"],
        linked["best_ndcg_mean"],
    )
    linked["spearman_diversity_ndcg"] = spearman_correlation(
        linked["topic_diversity"],
        linked["best_ndcg_mean"],
    )
    return linked.sort_values(["topic_model", "K"]).reset_index(drop=True)


def write_quality_recommendation_link(
    quality_path: str | Path,
    recommendation_path: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    quality = pd.read_csv(quality_path)
    recommendation = pd.read_csv(recommendation_path)
    linked = build_quality_recommendation_link(quality, recommendation)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    linked.to_csv(output, index=False)
    return linked


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Join topic quality and recommendation metrics.")
    parser.add_argument("--quality", required=True)
    parser.add_argument("--recommendation", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    linked = write_quality_recommendation_link(
        quality_path=args.quality,
        recommendation_path=args.recommendation,
        output_path=args.output,
    )
    print(linked.to_string(index=False))


if __name__ == "__main__":
    main()
