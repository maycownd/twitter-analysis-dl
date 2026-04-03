"""Create model performance visualizations from experiment outputs."""

from __future__ import annotations

import logging
from pathlib import Path

import click
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

LOGGER = logging.getLogger(__name__)


def plot_validation_leaderboard(metrics_csv: str | Path, output_png: str | Path) -> Path:
    df = pd.read_csv(metrics_csv).sort_values("f1_macro", ascending=False)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=df, x="model", y="f1_macro", hue="model", legend=False, ax=ax, palette="viridis")
    ax.set_title("Validation F1 Macro by Model")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Model")
    ax.set_ylabel("F1 Macro")
    fig.tight_layout()

    output_path = Path(output_png)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_confusion_from_predictions(prediction_csv: str | Path, output_png: str | Path) -> Path:
    df = pd.read_csv(prediction_csv)
    if not {"label", "prediction"}.issubset(df.columns):
        raise ValueError("Prediction file must include 'label' and 'prediction' columns for confusion matrix.")

    labels = sorted(df["label"].unique())
    cm = confusion_matrix(df["label"], df["prediction"], labels=labels)

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix")
    fig.tight_layout()

    output_path = Path(output_png)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


@click.command()
@click.argument("metrics_csv", type=click.Path(exists=True, path_type=Path))
@click.argument("prediction_csv", type=click.Path(exists=True, path_type=Path))
@click.argument("output_dir", type=click.Path(path_type=Path))
def main(metrics_csv, prediction_csv, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    leaderboard_path = plot_validation_leaderboard(metrics_csv, output_dir / "validation_leaderboard.png")
    confusion_path = plot_confusion_from_predictions(prediction_csv, output_dir / "confusion_matrix.png")

    LOGGER.info("Saved leaderboard chart to %s", leaderboard_path)
    LOGGER.info("Saved confusion matrix chart to %s", confusion_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    main()
