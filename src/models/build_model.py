"""Factory helpers to build candidate tweet sentiment models."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def build_logistic_regression_model(random_state: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=200, class_weight="balanced", random_state=random_state)),
        ]
    )


def build_linear_svm_model(random_state: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
            ("clf", LinearSVC(class_weight="balanced", random_state=random_state)),
        ]
    )


def build_naive_bayes_model() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]
    )

