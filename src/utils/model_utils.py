"""Model utilities for training, evaluation and persistence."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn import metrics


def load_split(path: str | Path) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError(f"Expected columns ['text', 'label'] in {path}")
    return df["text"], df["label"]


def classification_summary(y_true, y_pred) -> dict[str, float]:
    return {
        "accuracy": metrics.accuracy_score(y_true, y_pred),
        "precision_macro": metrics.precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": metrics.recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": metrics.f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def save_model(model, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str | Path):
    return joblib.load(path)
