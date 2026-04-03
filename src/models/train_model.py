"""Train and compare multiple sentiment models for tweet classification."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import click
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.utils.model_utils import classification_summary, load_split, save_model

LOGGER = logging.getLogger(__name__)


def _build_candidates(random_state: int = 42) -> dict[str, Pipeline]:
    base_vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)
    return {
        "logreg": Pipeline(
            [
                ("tfidf", base_vectorizer),
                ("clf", LogisticRegression(max_iter=200, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "linear_svm": Pipeline(
            [("tfidf", base_vectorizer), ("clf", LinearSVC(class_weight="balanced", random_state=random_state))]
        ),
        "naive_bayes": Pipeline([("tfidf", base_vectorizer), ("clf", MultinomialNB(alpha=0.5))]),
    }


def train_and_select(
    train_path: str | Path,
    validation_path: str | Path,
    output_dir: str | Path,
    random_state: int = 42,
) -> dict:
    x_train, y_train = load_split(train_path)
    x_val, y_val = load_split(validation_path)

    candidates = _build_candidates(random_state=random_state)
    metrics_table: list[dict] = []

    best_model_name = None
    best_model = None
    best_f1 = -1.0

    for name, model in candidates.items():
        LOGGER.info("Training %s", name)
        model.fit(x_train, y_train)
        preds = model.predict(x_val)
        summary = classification_summary(y_val, preds)
        summary["model"] = name
        metrics_table.append(summary)

        LOGGER.info("%s validation metrics: %s", name, summary)

        if summary["f1_macro"] > best_f1:
            best_f1 = summary["f1_macro"]
            best_model_name = name
            best_model = model

    assert best_model is not None

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    best_model_path = output_path / "best_model.joblib"
    save_model(best_model, best_model_path)

    metrics_df = pd.DataFrame(metrics_table).sort_values("f1_macro", ascending=False)
    metrics_path = output_path / "validation_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    val_preds = best_model.predict(x_val)
    report = classification_report(y_val, val_preds, zero_division=0)
    report_path = output_path / "best_model_validation_report.txt"
    report_path.write_text(report, encoding="utf-8")

    metadata = {
        "best_model": best_model_name,
        "best_f1_macro": best_f1,
        "best_model_path": str(best_model_path),
        "metrics_path": str(metrics_path),
        "validation_report_path": str(report_path),
    }
    (output_path / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata


@click.command()
@click.argument("train_path", type=click.Path(exists=True, path_type=Path))
@click.argument("validation_path", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option("--random-state", default=42, type=int, show_default=True)
def main(train_path, validation_path, output_dir, random_state):
    metadata = train_and_select(train_path, validation_path, output_dir, random_state=random_state)
    LOGGER.info("Best model: %s", metadata["best_model"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    main()
