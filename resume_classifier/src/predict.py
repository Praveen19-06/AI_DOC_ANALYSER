"""Command-line resume prediction entry point."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
import sys

import joblib

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, load_config
from src.preprocess import clean_text
from src.scoring import build_score_breakdown, compare_resume_with_jd
from src.skill_extractor import extract_skills
from src.storage import init_db, save_analysis
from src.text_extractor import extract_text_from_file
from src.utils import setup_logging


def load_artifacts():
    """Load the latest trained classifier and vectorizer."""

    model_path = MODELS_DIR / "latest_model.joblib"
    vectorizer_path = MODELS_DIR / "latest_vectorizer.joblib"

    if not model_path.exists() or not vectorizer_path.exists():
        raise FileNotFoundError("No trained model found. Run python src/train.py first.")

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_from_text(resume_text: str, job_description: str | None = None) -> dict[str, object]:
    """Predict the role and compute a score breakdown."""

    model, vectorizer = load_artifacts()
    cleaned_text = clean_text(resume_text)
    features = vectorizer.transform([cleaned_text])

    predicted_category = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    confidence = float(max(probabilities) * 100)

    score_breakdown = build_score_breakdown(resume_text, predicted_category, confidence, jd_text=job_description)
    detected_skills = extract_skills(resume_text)
    jd_match = compare_resume_with_jd(resume_text, job_description) if job_description else None

    return {
        "predicted_category": predicted_category,
        "confidence": confidence,
        "score_breakdown": score_breakdown,
        "detected_skills": detected_skills,
        "jd_match": jd_match,
    }


def parse_args() -> ArgumentParser:
    """Build the CLI argument parser."""

    parser = ArgumentParser(description="Predict resume category from a PDF or text file.")
    parser.add_argument("--file", type=str, required=True, help="Path to the resume PDF or text file")
    parser.add_argument("--jd", type=str, default=None, help="Optional path to a job description text file")
    return parser


def main() -> int:
    """Run the CLI prediction flow."""

    logger = setup_logging()
    config = load_config()
    init_db()

    args = parse_args().parse_args()
    resume_path = Path(args.file)
    jd_text = Path(args.jd).read_text(encoding="utf-8", errors="ignore") if args.jd else None

    if not resume_path.exists():
        logger.error("Resume file not found: %s", resume_path)
        return 1

    resume_text = extract_text_from_file(resume_path)
    if not resume_text.strip():
        logger.error("Could not extract any text from %s", resume_path)
        return 1

    result = predict_from_text(resume_text, jd_text)
    breakdown = result["score_breakdown"]

    print("\nPrediction Result")
    print("-----------------")
    print(f"Predicted Category : {result['predicted_category']}")
    print(f"Confidence         : {result['confidence']:.2f}%")
    print(f"Overall Score      : {breakdown.overall_score}/100")
    print(f"Top Skills         : {', '.join(result['detected_skills'][:config.top_skill_limit]) if result['detected_skills'] else 'None detected'}")

    if jd_text:
        print(f"JD Match           : {breakdown.jd_match_percent:.2f}%")
        print(f"Recommendation     : {compare_resume_with_jd(resume_text, jd_text)['recommendation']}")

    print("\nStrengths:")
    for item in breakdown.strengths:
        print(f"- {item}")

    print("\nWeaknesses:")
    for item in breakdown.weaknesses:
        print(f"- {item}")

    print("\nSuggestions:")
    for item in breakdown.suggestions:
        print(f"- {item}")

    save_analysis(
        {
            "resume_name": resume_path.name,
            "predicted_category": result["predicted_category"],
            "confidence": result["confidence"],
            "overall_score": breakdown.overall_score,
            "skill_match": breakdown.skills_score,
            "ats_score": breakdown.ats_score,
            "experience_score": breakdown.experience_score,
            "jd_match": breakdown.jd_match_percent,
            "extracted_skills": result["detected_skills"],
            "missing_skills": breakdown.missing_skills,
            "missing_keywords": breakdown.missing_keywords,
            "strengths": breakdown.strengths,
            "weaknesses": breakdown.weaknesses,
            "suggestions": breakdown.suggestions,
            "raw_text": resume_text,
            "jd_text": jd_text or "",
        }
    )

    logger.info("Analysis saved to SQLite history.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
