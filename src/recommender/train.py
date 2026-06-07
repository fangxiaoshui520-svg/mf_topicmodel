"""Train MF and MF+TopicReg models with ALS/Ridge."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.ranking_metrics import evaluate_topk
from src.evaluation.rating_metrics import mae, rmse
from src.recommender.mf_als import MFALS, MFALSConfig, MFTopicRegALS
from src.utils.config import load_config


def normalize_metric_key_value(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() == "all":
        return "all"
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer():
        return str(int(number))
    return str(number)


def metric_key_series(series: pd.Series) -> pd.Series:
    return series.map(normalize_metric_key_value)


def build_model(config: dict, item_topics: np.ndarray | None = None):
    training = config.get("training", {})
    regularization = config.get("regularization", {})
    model_config = MFALSConfig(
        latent_dim=int(training.get("latent_dim", training.get("num_topics", 20))),
        epochs=int(training.get("epochs", 20)),
        lambda_p=float(regularization.get("lambda_p", 0.01)),
        lambda_q=float(regularization.get("lambda_q", 0.01)),
        lambda_b=float(regularization.get("lambda_b", 0.01)),
        lambda_topic=float(regularization.get("lambda_topic", 0.0)),
        seed=int(training.get("seed", 42)),
    )
    if config.get("model") == "MF_TOPIC_REG":
        return MFTopicRegALS(model_config, item_topics=item_topics)
    return MFALS(model_config)


def evaluate_model(model, train: pd.DataFrame, test: pd.DataFrame, num_items: int, config: dict) -> dict[str, float]:
    predictions = model.predict_frame(test)
    result = {
        "RMSE": rmse(test["rating"].to_numpy(dtype=float), predictions),
        "MAE": mae(test["rating"].to_numpy(dtype=float), predictions),
    }
    eval_config = config.get("evaluation", {})
    result.update(
        evaluate_topk(
            model=model,
            train=train,
            test=test,
            num_items=num_items,
            k=int(eval_config.get("top_k", 10)),
            num_negative=eval_config.get("num_negative", 20),
            negative_seed=int(eval_config.get("negative_seed", 42)),
            strategy=eval_config.get("strategy"),
            positive_threshold=float(eval_config.get("positive_threshold", 4.0)),
        )
    )
    return result


def build_result_row(config: dict, metrics: dict) -> dict:
    training = config.get("training", {})
    regularization = config.get("regularization", {})
    experiment = config.get("experiment", {})
    dataset = config.get("dataset", {})
    num_topics = int(training.get("num_topics", training.get("latent_dim", 0)))
    latent_dim = int(training.get("latent_dim", num_topics))
    row = {
        "experiment_id": str(experiment.get("id", "")),
        "experiment_type": str(experiment.get("type", "")),
        "model": config.get("model", "MF"),
        "topic_model": str(config.get("topic_model", "")),
        "K": int(experiment.get("k", num_topics)),
        "num_topics": num_topics,
        "latent_dim": latent_dim,
        "seed": int(training.get("seed", experiment.get("seed", 42))),
        "lambda_topic": float(regularization.get("lambda_topic", 0.0)),
        "topic_path": str(dataset.get("topic_path", "")),
        **metrics,
    }
    return row


def upsert_metrics(output_path: str | Path, row: dict) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_row = pd.DataFrame([row])
    if path.exists():
        existing = pd.read_csv(path)
        for column in [
            "experiment_id",
            "model",
            "topic_model",
            "K",
            "latent_dim",
            "seed",
            "lambda_topic",
            "candidate_strategy",
            "num_negative",
        ]:
            if column not in existing.columns:
                existing[column] = ""
        if row.get("experiment_id"):
            mask = existing["experiment_id"].fillna("").astype(str) == str(row["experiment_id"])
        else:
            same_model = existing["model"].astype(str) == str(row["model"])
            same_topic = existing["topic_model"].fillna("").astype(str) == str(row["topic_model"])
            same_k = metric_key_series(existing["K"]) == normalize_metric_key_value(row.get("K", ""))
            same_latent_dim = metric_key_series(existing["latent_dim"]) == normalize_metric_key_value(
                row.get("latent_dim", "")
            )
            same_seed = metric_key_series(existing["seed"]) == normalize_metric_key_value(row.get("seed", ""))
            same_lambda = metric_key_series(existing["lambda_topic"]) == normalize_metric_key_value(
                row.get("lambda_topic", "")
            )
            same_strategy = existing["candidate_strategy"].fillna("").astype(str) == str(
                row.get("candidate_strategy", "")
            )
            existing_negative = existing["num_negative"].map(normalize_metric_key_value)
            row_negative = normalize_metric_key_value(row.get("num_negative", ""))
            same_negative = existing_negative == row_negative
            legacy_without_strategy = existing["candidate_strategy"].fillna("").astype(str) == ""
            mask = (
                same_model
                & same_topic
                & same_k
                & same_latent_dim
                & same_seed
                & same_lambda
                & ((same_strategy & same_negative) | legacy_without_strategy)
            )
        existing = existing[~mask]
        new_row = pd.concat([existing, new_row], ignore_index=True)
    if "num_negative" in new_row.columns:
        new_row["num_negative"] = new_row["num_negative"].map(normalize_metric_key_value)
    if "negative_seed" in new_row.columns:
        new_row["negative_seed"] = new_row["negative_seed"].map(normalize_metric_key_value)
    new_row.to_csv(path, index=False)


def run_training(config_path: str | Path, output_path: str | Path = "results/metrics.csv") -> dict:
    config = load_config(config_path)
    dataset = config["dataset"]
    train = pd.read_csv(dataset["train_path"])
    valid = pd.read_csv(dataset["valid_path"])
    test = pd.read_csv(dataset["test_path"])
    all_rows = pd.concat([train, valid, test], ignore_index=True)
    num_users = int(all_rows["user_idx"].max() + 1)
    num_items = int(all_rows["item_idx"].max() + 1)

    item_topics = None
    if config.get("model") == "MF_TOPIC_REG":
        item_topics = np.load(dataset["topic_path"])

    model = build_model(config, item_topics=item_topics)
    model.fit(train, num_users=num_users, num_items=num_items)
    metrics = evaluate_model(model, train, test, num_items, config)
    row = build_result_row(config, metrics)
    upsert_metrics(output_path, row)
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ALS/Ridge MF experiments.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="results/metrics.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    row = run_training(args.config, args.output)
    for key, value in row.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
