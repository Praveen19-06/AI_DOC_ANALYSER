"""Shared utility helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json
import logging
import re
from typing import Any


def setup_logging(log_file: Path | None = None) -> logging.Logger:
    """Create a consistent application logger."""

    logger = logging.getLogger("resume_classifier")
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def ensure_directory(path: Path) -> Path:
    """Create a directory if it does not exist."""

    path.mkdir(parents=True, exist_ok=True)
    return path


def timestamp() -> str:
    """Return a compact UTC timestamp for model versioning."""

    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def slugify(value: str) -> str:
    """Convert user-facing names into filesystem-friendly names."""

    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_") or "item"


def save_json(path: Path, payload: dict[str, Any]) -> None:
    """Persist JSON data with readable formatting."""

    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)


def load_json(path: Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read a JSON file or return a default mapping."""

    if not path.exists():
        return default or {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
