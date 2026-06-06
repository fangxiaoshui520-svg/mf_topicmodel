"""User-time data split utilities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


SPLIT_COLUMNS = ["review_id", "user_idx", "item_idx", "rating", "timestamp"]


def split_by_user_time(
    ratings: pd.DataFrame,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_parts: list[pd.DataFrame] = []
    valid_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, group in ratings.sort_values(["user_idx", "timestamp", "item_idx"]).groupby("user_idx"):
        group = group.reset_index(drop=True)
        n_rows = len(group)
        if n_rows < 3:
            train_parts.append(group.iloc[:0])
            valid_parts.append(group.iloc[:0])
            test_parts.append(group)
            continue
        if n_rows <= 10:
            train_parts.append(group.iloc[:-2])
            valid_parts.append(group.iloc[-2:-1])
            test_parts.append(group.iloc[-1:])
            continue

        train_end = max(1, int(n_rows * train_ratio))
        valid_end = max(train_end + 1, int(n_rows * (train_ratio + valid_ratio)))
        valid_end = min(valid_end, n_rows - 1)
        train_parts.append(group.iloc[:train_end])
        valid_parts.append(group.iloc[train_end:valid_end])
        test_parts.append(group.iloc[valid_end:])

    train = pd.concat(train_parts, ignore_index=True)[SPLIT_COLUMNS]
    valid = pd.concat(valid_parts, ignore_index=True)[SPLIT_COLUMNS]
    test = pd.concat(test_parts, ignore_index=True)[SPLIT_COLUMNS]
    return train, valid, test


def make_warm_start_splits(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    train_items = set(train["item_idx"].unique())
    valid_warm = valid[valid["item_idx"].isin(train_items)].copy().reset_index(drop=True)
    test_warm = test[test["item_idx"].isin(train_items)].copy().reset_index(drop=True)
    stats = {
        "valid_warm_rows": int(len(valid_warm)),
        "test_warm_rows": int(len(test_warm)),
        "valid_cold_rows_removed": int(len(valid) - len(valid_warm)),
        "test_cold_rows_removed": int(len(test) - len(test_warm)),
    }
    return valid_warm, test_warm, stats


def write_splits(
    ratings_path: str | Path,
    output_dir: str | Path,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
) -> dict[str, int]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    ratings = pd.read_csv(ratings_path)
    train, valid, test = split_by_user_time(ratings, train_ratio, valid_ratio)
    valid_warm, test_warm, warm_stats = make_warm_start_splits(train, valid, test)
    train.to_csv(output / "train.csv", index=False)
    valid.to_csv(output / "valid.csv", index=False)
    test.to_csv(output / "test.csv", index=False)
    valid_warm.to_csv(output / "valid_warm.csv", index=False)
    test_warm.to_csv(output / "test_warm.csv", index=False)
    stats = {
        "train_rows": int(len(train)),
        "valid_rows": int(len(valid)),
        "test_rows": int(len(test)),
        "split_policy": "user_time_order_leave_one_out_for_users_with_10_or_fewer_interactions",
        **warm_stats,
    }
    (output / "split_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split ratings by user time order.")
    parser.add_argument("--ratings-path", default="data/processed/ratings.csv")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--valid-ratio", type=float, default=0.1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats = write_splits(
        ratings_path=args.ratings_path,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
