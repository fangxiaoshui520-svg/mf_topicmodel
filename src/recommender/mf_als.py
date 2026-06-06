"""Matrix factorization trained with ALS/Ridge subproblems."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MFALSConfig:
    latent_dim: int = 20
    epochs: int = 20
    lambda_p: float = 0.01
    lambda_q: float = 0.01
    lambda_b: float = 0.01
    lambda_topic: float = 0.0
    seed: int = 42
    min_rating: float = 1.0
    max_rating: float = 5.0


class MFALS:
    def __init__(self, config: MFALSConfig | None = None):
        self.config = config or MFALSConfig()
        self.global_mean = 0.0
        self.user_factors = np.empty((0, self.config.latent_dim))
        self.item_factors = np.empty((0, self.config.latent_dim))
        self.user_bias = np.empty(0)
        self.item_bias = np.empty(0)

    def initialize(self, ratings: pd.DataFrame, num_users: int | None = None, num_items: int | None = None):
        rng = np.random.default_rng(self.config.seed)
        n_users = int(num_users if num_users is not None else ratings["user_idx"].max() + 1)
        n_items = int(num_items if num_items is not None else ratings["item_idx"].max() + 1)
        scale = 0.05
        self.user_factors = rng.normal(0.0, scale, size=(n_users, self.config.latent_dim))
        self.item_factors = rng.normal(0.0, scale, size=(n_items, self.config.latent_dim))
        self.user_bias = np.zeros(n_users, dtype=float)
        self.item_bias = np.zeros(n_items, dtype=float)
        self.global_mean = float(ratings["rating"].mean()) if len(ratings) else 0.0
        return self

    def fit(self, ratings: pd.DataFrame, num_users: int | None = None, num_items: int | None = None):
        self.initialize(ratings, num_users=num_users, num_items=num_items)
        ratings = ratings[["user_idx", "item_idx", "rating"]].copy()
        for _ in range(self.config.epochs):
            self._update_biases(ratings)
            self._update_user_factors(ratings)
            self._update_item_factors(ratings)
        return self

    def _update_biases(self, ratings: pd.DataFrame) -> None:
        for user_idx, group in ratings.groupby("user_idx"):
            items = group["item_idx"].to_numpy(dtype=int)
            residual = (
                group["rating"].to_numpy(dtype=float)
                - self.global_mean
                - self.item_bias[items]
                - np.sum(self.user_factors[int(user_idx)] * self.item_factors[items], axis=1)
            )
            self.user_bias[int(user_idx)] = residual.sum() / (self.config.lambda_b + len(group))

        for item_idx, group in ratings.groupby("item_idx"):
            users = group["user_idx"].to_numpy(dtype=int)
            residual = (
                group["rating"].to_numpy(dtype=float)
                - self.global_mean
                - self.user_bias[users]
                - np.sum(self.user_factors[users] * self.item_factors[int(item_idx)], axis=1)
            )
            self.item_bias[int(item_idx)] = residual.sum() / (self.config.lambda_b + len(group))

    def _update_user_factors(self, ratings: pd.DataFrame) -> None:
        identity = np.eye(self.config.latent_dim)
        for user_idx, group in ratings.groupby("user_idx"):
            items = group["item_idx"].to_numpy(dtype=int)
            item_factors = self.item_factors[items]
            residual = (
                group["rating"].to_numpy(dtype=float)
                - self.global_mean
                - self.user_bias[int(user_idx)]
                - self.item_bias[items]
            )
            left = item_factors.T @ item_factors + self.config.lambda_p * identity
            right = item_factors.T @ residual
            self.user_factors[int(user_idx)] = np.linalg.solve(left, right)

    def _update_item_factors(self, ratings: pd.DataFrame) -> None:
        for item_idx, group in ratings.groupby("item_idx"):
            users = group["user_idx"].to_numpy(dtype=int)
            residual = (
                group["rating"].to_numpy(dtype=float)
                - self.global_mean
                - self.user_bias[users]
                - self.item_bias[int(item_idx)]
            )
            self.item_factors[int(item_idx)] = self.solve_item_vector(
                self.user_factors[users],
                residual,
                item_idx=int(item_idx),
            )

    def solve_item_vector(
        self,
        user_factors: np.ndarray,
        residuals: np.ndarray,
        item_idx: int,
    ) -> np.ndarray:
        identity = np.eye(self.config.latent_dim)
        left = user_factors.T @ user_factors + self.config.lambda_q * identity
        right = user_factors.T @ residuals
        return np.linalg.solve(left, right)

    def predict(self, user_idx: int, item_idx: int) -> float:
        if user_idx >= len(self.user_bias) or item_idx >= len(self.item_bias):
            return float(np.clip(self.global_mean, self.config.min_rating, self.config.max_rating))
        score = (
            self.global_mean
            + self.user_bias[user_idx]
            + self.item_bias[item_idx]
            + float(self.user_factors[user_idx] @ self.item_factors[item_idx])
        )
        return float(np.clip(score, self.config.min_rating, self.config.max_rating))

    def predict_frame(self, ratings: pd.DataFrame) -> np.ndarray:
        return np.array(
            [self.predict(int(row.user_idx), int(row.item_idx)) for row in ratings.itertuples()],
            dtype=float,
        )


class MFTopicRegALS(MFALS):
    def __init__(self, config: MFALSConfig | None = None, item_topics: np.ndarray | None = None):
        super().__init__(config=config)
        self.item_topics = None if item_topics is None else np.asarray(item_topics, dtype=float)

    def fit(self, ratings: pd.DataFrame, num_users: int | None = None, num_items: int | None = None):
        if self.item_topics is None:
            raise ValueError("item_topics is required for MFTopicRegALS")
        if self.item_topics.shape[1] != self.config.latent_dim:
            raise ValueError("latent_dim must equal num_topics for direct topic regularization")
        return super().fit(ratings, num_users=num_users, num_items=num_items)

    def solve_item_vector(
        self,
        user_factors: np.ndarray,
        residuals: np.ndarray,
        item_idx: int,
    ) -> np.ndarray:
        if self.item_topics is None:
            return super().solve_item_vector(user_factors, residuals, item_idx)
        identity = np.eye(self.config.latent_dim)
        topic = self.item_topics[item_idx]
        left = (
            user_factors.T @ user_factors
            + (self.config.lambda_q + self.config.lambda_topic) * identity
        )
        right = user_factors.T @ residuals + self.config.lambda_topic * topic
        return np.linalg.solve(left, right)
