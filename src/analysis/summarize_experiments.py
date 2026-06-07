"""Aggregate experiment metrics into mean/std summary tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


GROUP_COLUMNS = ["experiment_type", "model", "topic_model", "K", "lambda_topic"]
METRIC_COLUMNS = ["RMSE", "MAE", "Precision@10", "Recall@10", "HR@10", "NDCG@10"]


def summarize_metrics(raw: pd.DataFrame) -> pd.DataFrame:
    group_columns = [column for column in GROUP_COLUMNS if column in raw.columns]
    metric_columns = [column for column in METRIC_COLUMNS if column in raw.columns]
    if not group_columns:
        raise ValueError("raw metrics must include at least one grouping column")
    if not metric_columns:
        raise ValueError("raw metrics must include at least one metric column")

    summary = raw.groupby(group_columns, dropna=False)[metric_columns].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    return summary


def summarize_file(input_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(input_path)
    summary = summarize_metrics(raw)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize experiment metrics with mean/std.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = summarize_file(args.input, args.output)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
