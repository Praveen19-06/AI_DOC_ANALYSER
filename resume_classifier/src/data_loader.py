"""Load training data from resume category folders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import RESUMES_DIR
from .text_extractor import extract_text_from_pdf


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def discover_resume_files(base_dir: Path | None = None) -> list[tuple[str, Path]]:
    """Find resume files grouped by folder name."""

    root = base_dir or RESUMES_DIR
    if not root.exists():
        return []

    found: list[tuple[str, Path]] = []
    for category_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for file_path in sorted(category_dir.rglob("*")):
            if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append((category_dir.name, file_path))
    return found


def _load_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_resume_text(path: Path) -> str:
    """Load a single resume as plain text."""

    if path.suffix.lower() == ".pdf":
        return extract_text_from_pdf(path)
    return _load_text_file(path)


def load_training_dataset(base_dir: Path | None = None) -> pd.DataFrame:
    """Build a training dataframe with `text` and `label` columns."""

    rows: list[dict[str, str]] = []
    for label, file_path in discover_resume_files(base_dir):
        text = load_resume_text(file_path).strip()
        if not text:
            continue
        rows.append({"label": label, "text": text, "source_path": str(file_path)})

    return pd.DataFrame(rows)


def dataset_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return counts per category for logging and debugging."""

    if frame.empty:
        return pd.DataFrame(columns=["label", "count"])
    return frame.groupby("label", as_index=False).size().rename(columns={"size": "count"})
