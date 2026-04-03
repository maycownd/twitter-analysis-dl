"""Feature engineering helpers for tweet analysis."""

from __future__ import annotations

import pandas as pd


def add_text_meta_features(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Add lightweight interpretable text features.

    Features:
    - char_len: number of characters
    - word_len: number of whitespace-separated tokens
    - exclamation_count: count of '!'
    - question_count: count of '?'
    - uppercase_ratio: ratio of uppercase characters
    """
    out = df.copy()
    series = out[text_col].fillna("").astype(str)

    out["char_len"] = series.str.len()
    out["word_len"] = series.str.split().str.len()
    out["exclamation_count"] = series.str.count(r"!")
    out["question_count"] = series.str.count(r"\?")

    upper_chars = series.str.count(r"[A-Z]")
    out["uppercase_ratio"] = (upper_chars / out["char_len"].clip(lower=1)).fillna(0.0)
    return out
