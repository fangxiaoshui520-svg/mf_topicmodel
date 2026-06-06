"""Text preparation utilities for comment-level topic models."""

from __future__ import annotations

import re

import pandas as pd


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "his",
    "i",
    "in",
    "is",
    "it",
    "its",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "she",
    "so",
    "that",
    "the",
    "their",
    "them",
    "this",
    "to",
    "very",
    "was",
    "we",
    "were",
    "with",
    "you",
    "your",
}

TOKEN_RE = re.compile(r"[a-z][a-z']+")


def tokenize(text: str, min_len: int = 2) -> list[str]:
    tokens = TOKEN_RE.findall(str(text).lower())
    return [
        token.strip("'")
        for token in tokens
        if len(token.strip("'")) >= min_len and token.strip("'") not in STOPWORDS
    ]


def select_train_reviews(reviews: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    selected = train[["review_id"]].merge(reviews, on="review_id", how="inner")
    return selected.sort_values("review_id").reset_index(drop=True)


def tokenized_texts(reviews: pd.DataFrame) -> tuple[list[list[str]], list[str]]:
    token_lists = [tokenize(text) for text in reviews["review_text"].fillna("")]
    text_lists = [" ".join(tokens) for tokens in token_lists]
    return token_lists, text_lists
