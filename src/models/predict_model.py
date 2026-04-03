"""Generate predictions from a trained sentiment model."""

from __future__ import annotations

import logging
from pathlib import Path

import click
import pandas as pd

from src.utils.model_utils import classification_summary, load_model
from src.utils.twitter_utils import normalize_tweet

LOGGER = logging.getLogger(__name__)


def run_predictions(model_path: str | Path, input_path: str | Path, output_path: str | Path) -> dict[str, float] | None:
    model = load_model(model_path)
    df = pd.read_csv(input_path)

    if "text" not in df.columns:
        raise ValueError("Input file must include a 'text' column.")

    df = df.copy()
    df["text_clean"] = df["text"].astype(str).map(normalize_tweet)
    df["prediction"] = model.predict(df["text_clean"])

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    if "label" in df.columns:
        summary = classification_summary(df["label"], df["prediction"])
        LOGGER.info("Prediction metrics: %s", summary)
        return summary

    return None


@click.command()
@click.argument("model_path", type=click.Path(exists=True, path_type=Path))
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.argument("output_path", type=click.Path(path_type=Path))
def main(model_path, input_path, output_path):
    run_predictions(model_path, input_path, output_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    main()
