# -*- coding: utf-8 -*-
"""Build cleaned train/validation/test datasets from raw tweet files."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import click
import pandas as pd
from dotenv import find_dotenv, load_dotenv
from sklearn.model_selection import train_test_split

from src.utils.twitter_utils import normalize_tweet

LOGGER = logging.getLogger(__name__)

TEXT_COLUMN_CANDIDATES = ("text", "tweet", "tweet_text", "content")
LABEL_COLUMN_CANDIDATES = ("label", "sentiment", "target", "class")


def _load_raw_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return pd.DataFrame(rows)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return pd.DataFrame(data)
    raise ValueError(f"Unsupported file type: {path}")


def _resolve_columns(df: pd.DataFrame, text_col: str | None, label_col: str | None) -> tuple[str, str]:
    if text_col is None:
        text_col = next((c for c in TEXT_COLUMN_CANDIDATES if c in df.columns), None)
    if label_col is None:
        label_col = next((c for c in LABEL_COLUMN_CANDIDATES if c in df.columns), None)

    if text_col is None or label_col is None:
        raise ValueError(
            f"Unable to infer columns. Available columns: {list(df.columns)}; "
            "use --text-column and --label-column to specify them."
        )

    return text_col, label_col


def build_dataset(
    input_filepath: Path,
    output_filepath: Path,
    text_column: str | None = None,
    label_column: str | None = None,
    test_size: float = 0.2,
    validation_size: float = 0.1,
    random_state: int = 42,
) -> dict[str, Path]:
    """Run data processing script to create model-ready data files."""
    input_path = Path(input_filepath)
    output_path = Path(output_filepath)
    output_path.mkdir(parents=True, exist_ok=True)

    df = _load_raw_file(input_path)
    text_column, label_column = _resolve_columns(df, text_column, label_column)

    dataset = df[[text_column, label_column]].rename(columns={text_column: "text", label_column: "label"})
    dataset = dataset.dropna(subset=["text", "label"]).copy()
    dataset["text"] = dataset["text"].astype(str).map(normalize_tweet)

    train_df, test_df = train_test_split(
        dataset,
        test_size=test_size,
        stratify=dataset["label"],
        random_state=random_state,
    )
    val_relative_size = validation_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_df,
        test_size=val_relative_size,
        stratify=train_df["label"],
        random_state=random_state,
    )

    outputs = {
        "train": output_path / "train.csv",
        "validation": output_path / "validation.csv",
        "test": output_path / "test.csv",
        "full": output_path / "dataset_clean.csv",
    }

    train_df.to_csv(outputs["train"], index=False)
    val_df.to_csv(outputs["validation"], index=False)
    test_df.to_csv(outputs["test"], index=False)
    dataset.to_csv(outputs["full"], index=False)

    LOGGER.info("Saved cleaned datasets to %s", output_path)
    LOGGER.info("Rows -> train: %d | validation: %d | test: %d", len(train_df), len(val_df), len(test_df))
    return outputs


@click.command()
@click.argument("input_filepath", type=click.Path(exists=True, path_type=Path))
@click.argument("output_filepath", type=click.Path(path_type=Path))
@click.option("--text-column", default=None, help="Column containing tweet text.")
@click.option("--label-column", default=None, help="Column containing class labels.")
@click.option("--test-size", default=0.2, type=float, show_default=True)
@click.option("--validation-size", default=0.1, type=float, show_default=True)
def main(input_filepath, output_filepath, text_column, label_column, test_size, validation_size):
    build_dataset(input_filepath, output_filepath, text_column, label_column, test_size, validation_size)


if __name__ == "__main__":
    log_fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    logging.basicConfig(level=logging.INFO, format=log_fmt)

    load_dotenv(find_dotenv())
    main()
