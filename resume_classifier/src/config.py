"""Application configuration helpers.

The project keeps configuration in code by default so that it runs out of the box.
If a `config.json` file exists next to the project root, its values override the
defaults. This keeps the app beginner-friendly while still supporting local
customization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
from typing import Any, Dict


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RESUMES_DIR = DATA_DIR / "resumes"
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"
DB_PATH = DATA_DIR / "resume_history.db"
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"


@dataclass(slots=True)
class AppConfig:
    """Runtime settings used across training, prediction, and the UI."""

    model_name: str = "logistic_regression"
    test_size: float = 0.2
    random_state: int = 42
    max_features: int = 5000
    ngram_min: int = 1
    ngram_max: int = 2
    ocr_min_text_length: int = 40
    confidence_threshold: float = 0.0
    top_skill_limit: int = 10
    job_roles: list[str] = field(
        default_factory=lambda: [
            "Data Science",
            "Machine Learning",
            "Full Stack Developer",
            "Frontend Developer",
            "Backend Developer",
            "DevOps Engineer",
            "Cloud Engineer",
            "Cyber Security",
            "Mobile App Developer",
            "UI/UX Designer",
        ]
    )


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load settings from JSON, falling back to safe defaults."""

    path = config_path or DEFAULT_CONFIG_PATH
    config = AppConfig()

    if not path.exists():
        return config

    try:
        with path.open("r", encoding="utf-8") as handle:
            raw_config: Dict[str, Any] = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return config

    for field_name in config.__dataclass_fields__:
        if field_name in raw_config:
            setattr(config, field_name, raw_config[field_name])

    return config
