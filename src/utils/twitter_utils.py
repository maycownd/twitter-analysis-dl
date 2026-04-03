"""Utilities for cleaning and normalizing tweet text."""

from __future__ import annotations

import re
import string
from typing import Iterable

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
MULTISPACE_RE = re.compile(r"\s+")


def remove_url(txt: str) -> str:
    """Remove URLs from a text string."""
    return URL_RE.sub(" ", txt)


def normalize_tweet(
    text: str,
    lowercase: bool = True,
    keep_hashtag_text: bool = True,
    remove_mentions: bool = True,
) -> str:
    """Normalize tweet text for downstream modeling.

    Parameters
    ----------
    text:
        Raw tweet text.
    lowercase:
        Lowercase text after normalization.
    keep_hashtag_text:
        Convert `#Topic` to `Topic` instead of removing it.
    remove_mentions:
        Remove @mentions from tweet body.
    """
    cleaned = remove_url(text)

    if remove_mentions:
        cleaned = MENTION_RE.sub(" ", cleaned)

    if keep_hashtag_text:
        cleaned = HASHTAG_RE.sub(r" \1 ", cleaned)
    else:
        cleaned = HASHTAG_RE.sub(" ", cleaned)

    cleaned = cleaned.translate(str.maketrans("", "", string.punctuation.replace("_", "")))
    cleaned = MULTISPACE_RE.sub(" ", cleaned).strip()

    if lowercase:
        cleaned = cleaned.lower()

    return cleaned


def normalize_corpus(texts: Iterable[str]) -> list[str]:
    """Normalize a sequence of tweets."""
    return [normalize_tweet(text or "") for text in texts]
