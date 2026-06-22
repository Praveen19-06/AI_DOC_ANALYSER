"""SQLite persistence for resume analysis history."""

from __future__ import annotations

from datetime import datetime
import json
import sqlite3
from pathlib import Path
from typing import Any

from .config import DB_PATH
from .utils import ensure_directory


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with rows accessible by name."""

    path = db_path or DB_PATH
    ensure_directory(path.parent)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def init_db(db_path: Path | None = None) -> None:
    """Create the analysis history table if it does not exist."""

    connection = get_connection(db_path)
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                resume_name TEXT,
                predicted_category TEXT,
                confidence REAL,
                overall_score INTEGER,
                skill_match REAL,
                ats_score INTEGER,
                experience_score INTEGER,
                jd_match REAL,
                extracted_skills TEXT,
                missing_skills TEXT,
                missing_keywords TEXT,
                strengths TEXT,
                weaknesses TEXT,
                suggestions TEXT,
                raw_text TEXT,
                jd_text TEXT
            )
            """
        )
        connection.commit()
    finally:
        connection.close()


def save_analysis(result: dict[str, Any], db_path: Path | None = None) -> None:
    """Persist a single resume analysis result."""

    init_db(db_path)
    connection = get_connection(db_path)
    try:
        connection.execute(
            """
            INSERT INTO analysis_history (
                created_at, resume_name, predicted_category, confidence,
                overall_score, skill_match, ats_score, experience_score,
                jd_match, extracted_skills, missing_skills, missing_keywords,
                strengths, weaknesses, suggestions, raw_text, jd_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.utcnow().isoformat(timespec="seconds"),
                result.get("resume_name", "uploaded_resume"),
                result.get("predicted_category", "Unknown"),
                result.get("confidence", 0.0),
                result.get("overall_score", 0),
                result.get("skill_match", 0.0),
                result.get("ats_score", 0),
                result.get("experience_score", 0),
                result.get("jd_match", 0.0),
                json.dumps(result.get("extracted_skills", [])),
                json.dumps(result.get("missing_skills", [])),
                json.dumps(result.get("missing_keywords", [])),
                json.dumps(result.get("strengths", [])),
                json.dumps(result.get("weaknesses", [])),
                json.dumps(result.get("suggestions", [])),
                result.get("raw_text", ""),
                result.get("jd_text", ""),
            ),
        )
        connection.commit()
    finally:
        connection.close()


def fetch_history(limit: int = 25, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Retrieve recent analysis rows for the dashboard."""

    init_db(db_path)
    connection = get_connection(db_path)
    try:
        rows = connection.execute(
            """
            SELECT *
            FROM analysis_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()
