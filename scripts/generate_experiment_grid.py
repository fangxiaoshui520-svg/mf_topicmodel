"""Generate reproducible ablation, sensitivity, and stability experiment configs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd


DEFAULT_SEEDS = [42, 2024, 2026]
DEFAULT_TOPIC_COUNTS = [5, 10, 15, 20]
DEFAULT_LAMBDAS = [0.001, 0.01, 0.05, 0.1, 0.5]
TOPIC_MODELS = ["LDA", "BTM"]
ABLATED_LAMBDAS = [0.0, 0.05]


@dataclass(frozen=True)
class ExperimentPlan:
    experiments: list[dict]
    topic_jobs: list[dict]


def format_float_token(value: float) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def topic_prefix(topic_model: str, k: int, seed: int) -> str:
    return f"{topic_model.lower()}_k{k}_seed{seed}"


def make_topic_job(topic_model: str, k: int, seed: int) -> dict:
    prefix = topic_prefix(topic_model, k, seed)
    module = "src.topic_model.lda_model" if topic_model == "LDA" else "src.topic_model.btm_model"
    return {
        "topic_model": topic_model,
        "K": k,
        "seed": seed,
        "module": module,
        "output_dir": "data/topic_features/grid",
        "output_prefix": prefix,
        "comment_topic_path": f"data/topic_features/grid/{prefix}_comment_topic.csv",
        "item_topic_path": f"data/topic_features/grid/{prefix}_item_topic.npy",
        "topic_words_path": f"data/topic_features/grid/{prefix}_topic_words.json",
    }


def make_mf_experiment(experiment_type: str, k: int, seed: int) -> dict:
    experiment_id = f"{experiment_type}_mf_k{k}_seed{seed}"
    return {
        "experiment_id": experiment_id,
        "experiment_type": experiment_type,
        "model": "MF",
        "topic_model": "",
        "K": k,
        "lambda_topic": 0.0,
        "seed": seed,
        "config_path": f"configs/generated/{experiment_type}/{experiment_id}.yaml",
        "output_path": f"results/{experiment_type}_raw.csv",
        "topic_path": "",
    }


def make_topic_experiment(experiment_type: str, topic_model: str, k: int, lambda_topic: float, seed: int) -> dict:
    lambda_token = format_float_token(lambda_topic)
    model_token = topic_model.lower()
    experiment_id = f"{experiment_type}_{model_token}_k{k}_lam{lambda_token}_seed{seed}"
    topic_job = make_topic_job(topic_model, k, seed)
    return {
        "experiment_id": experiment_id,
        "experiment_type": experiment_type,
        "model": "MF_TOPIC_REG",
        "topic_model": topic_model,
        "K": k,
        "lambda_topic": lambda_topic,
        "seed": seed,
        "config_path": f"configs/generated/{experiment_type}/{experiment_id}.yaml",
        "output_path": f"results/{experiment_type}_raw.csv",
        "topic_path": topic_job["item_topic_path"],
    }


def unique_topic_jobs(experiments: Iterable[dict]) -> list[dict]:
    jobs: dict[tuple[str, int, int], dict] = {}
    for experiment in experiments:
        topic_model = experiment["topic_model"]
        if not topic_model:
            continue
        key = (topic_model, int(experiment["K"]), int(experiment["seed"]))
        jobs[key] = make_topic_job(*key)
    return [jobs[key] for key in sorted(jobs)]


def build_experiment_plan(
    seeds: list[int] | None = None,
    topic_counts: list[int] | None = None,
    lambdas: list[float] | None = None,
) -> ExperimentPlan:
    seeds = seeds or DEFAULT_SEEDS
    topic_counts = topic_counts or DEFAULT_TOPIC_COUNTS
    lambdas = lambdas or DEFAULT_LAMBDAS
    ablation_k = max(topic_counts)

    experiments: list[dict] = []
    for seed in seeds:
        for k in topic_counts:
            experiments.append(make_mf_experiment("mf_baseline", k, seed))
        for topic_model in TOPIC_MODELS:
            for lambda_topic in ABLATED_LAMBDAS:
                experiments.append(make_topic_experiment("ablation", topic_model, ablation_k, lambda_topic, seed))
            for k in topic_counts:
                for lambda_topic in lambdas:
                    experiments.append(make_topic_experiment("sensitivity", topic_model, k, lambda_topic, seed))

    return ExperimentPlan(experiments=experiments, topic_jobs=unique_topic_jobs(experiments))


def yaml_scalar(value) -> str:
    if value == "":
        return '""'
    return str(value)


def render_config(row: dict) -> str:
    dataset_lines = [
        "  train_path: data/processed/train.csv",
        "  valid_path: data/processed/valid_warm.csv",
        "  test_path: data/processed/test_warm.csv",
    ]
    if row["topic_path"]:
        dataset_lines.append(f"  topic_path: {row['topic_path']}")
    topic_model_line = f"topic_model: {row['topic_model']}\n" if row["topic_model"] else ""
    return (
        f"model: {row['model']}\n"
        f"{topic_model_line}"
        "experiment:\n"
        f"  id: {row['experiment_id']}\n"
        f"  type: {row['experiment_type']}\n"
        f"  k: {row['K']}\n"
        f"  seed: {row['seed']}\n"
        "dataset:\n"
        + "\n".join(dataset_lines)
        + "\n"
        "training:\n"
        f"  latent_dim: {row['K']}\n"
        f"  num_topics: {row['K']}\n"
        "  epochs: 30\n"
        "  early_stop: 10\n"
        f"  seed: {row['seed']}\n"
        "regularization:\n"
        "  lambda_p: 0.01\n"
        "  lambda_q: 0.01\n"
        "  lambda_b: 0.01\n"
        f"  lambda_topic: {row['lambda_topic']}\n"
        "evaluation:\n"
        "  top_k: 10\n"
        "  strategy: all_candidate\n"
        "  num_negative: all\n"
        f"  negative_seed: {row['seed']}\n"
        "  positive_threshold: 4.0\n"
    )


def write_experiment_files(root: str | Path, plan: ExperimentPlan) -> None:
    root_path = Path(root)
    results_dir = root_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.DataFrame(plan.experiments)
    topic_jobs = pd.DataFrame(plan.topic_jobs)
    manifest.to_csv(results_dir / "experiment_manifest.csv", index=False)
    topic_jobs.to_csv(results_dir / "topic_jobs.csv", index=False)

    for row in plan.experiments:
        config_path = root_path / row["config_path"]
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(render_config(row), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate experiment grid configs and manifests.")
    parser.add_argument("--root", default=".")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = build_experiment_plan()
    write_experiment_files(args.root, plan)
    print(f"experiments: {len(plan.experiments)}")
    print(f"topic_jobs: {len(plan.topic_jobs)}")


if __name__ == "__main__":
    main()
