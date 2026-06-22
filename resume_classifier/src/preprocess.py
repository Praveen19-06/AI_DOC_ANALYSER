"""Text cleaning and preprocessing utilities."""

from __future__ import annotations

import re
from typing import Iterable

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


STOP_WORDS = set(ENGLISH_STOP_WORDS)


def clean_text(text: str) -> str:
    """Normalize resume text for vectorization.

    The function keeps technical tokens such as `C++`, `Node.js`, and `PyTorch`
    readable by avoiding aggressive punctuation stripping.
    """

    if not text:
        return ""

    text = text.replace("\x0c", " ")
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#./\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    tokens = [token for token in text.split() if token not in STOP_WORDS]
    return " ".join(tokens).strip()


def preprocess_texts(texts: Iterable[str]) -> list[str]:
    """Apply :func:`clean_text` to a collection of documents."""

    return [clean_text(text) for text in texts]
