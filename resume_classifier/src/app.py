"""Streamlit web application for resume classification and scoring."""

from __future__ import annotations

from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import MODELS_DIR, UPLOADS_DIR, load_config
from src.preprocess import clean_text
from src.scoring import build_score_breakdown, compare_resume_with_jd
from src.skill_extractor import extract_skills
from src.storage import fetch_history, init_db, save_analysis
from src.text_extractor import extract_text_from_file
from src.utils import ensure_directory


st.set_page_config(page_title="AI Resume Classifier", page_icon="📄", layout="wide")


def load_artifacts():
    """Load the latest inference artifacts."""

    model_path = MODELS_DIR / "latest_model.joblib"
    vectorizer_path = MODELS_DIR / "latest_vectorizer.joblib"
    if not model_path.exists() or not vectorizer_path.exists():
        return None, None
    return joblib.load(model_path), joblib.load(vectorizer_path)


def render_metric_card(title: str, value: str, description: str) -> None:
    """Render a small dashboard card."""

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def format_list(items: list[str]) -> str:
    """Convert a list into a readable comma-separated string."""

    return ", ".join(items) if items else "None"


def predict_resume(resume_text: str, jd_text: str | None = None) -> dict[str, object]:
    """Run the model and return a structured result payload."""

    model, vectorizer = load_artifacts()
    if model is None or vectorizer is None:
        raise FileNotFoundError("Train the model first using python src/train.py")

    cleaned_text = clean_text(resume_text)
    features = vectorizer.transform([cleaned_text])
    predicted_category = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    confidence = float(max(probabilities) * 100)
    breakdown = build_score_breakdown(resume_text, predicted_category, confidence, jd_text=jd_text)
    detected_skills = extract_skills(resume_text)
    jd_match = compare_resume_with_jd(resume_text, jd_text) if jd_text else None

    return {
        "predicted_category": predicted_category,
        "confidence": confidence,
        "breakdown": breakdown,
        "detected_skills": detected_skills,
        "jd_match": jd_match,
    }


def main() -> None:
    """Render the dashboard."""

    load_config()
    ensure_directory(UPLOADS_DIR)
    init_db()

    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top left, #102340 0%, #07111f 45%, #04080f 100%);
            color: #f5f7fb;
        }
        .hero {
            padding: 1.6rem 1.8rem;
            border-radius: 24px;
            background: linear-gradient(135deg, rgba(14, 34, 64, 0.95), rgba(30, 60, 110, 0.8));
            border: 1px solid rgba(255, 255, 255, 0.12);
            box-shadow: 0 18px 50px rgba(0, 0, 0, 0.28);
        }
        .hero h1, .hero p { margin: 0; }
        .metric-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(10px);
            min-height: 130px;
        }
        .metric-title { font-size: 0.82rem; letter-spacing: 0.08em; text-transform: uppercase; color: #b9c6da; }
        .metric-value { font-size: 2rem; font-weight: 800; margin-top: 0.35rem; color: #ffffff; }
        .metric-description { margin-top: 0.35rem; color: #c7d1df; font-size: 0.9rem; }
        .section-card {
            padding: 1rem 1.1rem;
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.08);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
            <h1>AI Resume Classification System</h1>
            <p>Classify resumes, score them out of 100, compare against a job description, and store the analysis history.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sidebar_tab = st.sidebar.radio("View", ["Analyze Resume", "History", "About"], index=0)

    if sidebar_tab == "About":
        st.write("This system uses TF-IDF + Logistic Regression by default and supports OCR, JD matching, and SQLite history.")
        st.write("Run python src/train.py before using the app.")
        return

    if sidebar_tab == "History":
        st.subheader("Recent Analysis History")
        history = fetch_history(limit=50)
        if not history:
            st.info("No saved analyses yet.")
            return
        frame = pd.DataFrame(history)
        if not frame.empty:
            st.dataframe(
                frame[["created_at", "resume_name", "predicted_category", "confidence", "overall_score", "jd_match"]],
                use_container_width=True,
                hide_index=True,
            )
        return

    uploaded_file = st.file_uploader("Upload Resume PDF", type=["pdf"])
    job_description_text = st.text_area("Paste Job Description (optional)", height=200, placeholder="Paste the job description here to compare the resume against it.")

    if uploaded_file is None:
        st.info("Upload a PDF resume to begin analysis.")
        return

    resume_text = extract_text_from_file(uploaded_file.getvalue())
    if not resume_text.strip():
        st.error("Could not extract text from the uploaded PDF.")
        return

    try:
        result = predict_resume(resume_text, job_description_text.strip() or None)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    breakdown = result["breakdown"]
    jd_result = result["jd_match"]
    detected_skills = result["detected_skills"]

    save_analysis(
        {
            "resume_name": uploaded_file.name,
            "predicted_category": result["predicted_category"],
            "confidence": result["confidence"],
            "overall_score": breakdown.overall_score,
            "skill_match": breakdown.skills_score,
            "ats_score": breakdown.ats_score,
            "experience_score": breakdown.experience_score,
            "jd_match": breakdown.jd_match_percent,
            "extracted_skills": detected_skills,
            "missing_skills": breakdown.missing_skills,
            "missing_keywords": breakdown.missing_keywords,
            "strengths": breakdown.strengths,
            "weaknesses": breakdown.weaknesses,
            "suggestions": breakdown.suggestions,
            "raw_text": resume_text,
            "jd_text": job_description_text,
        }
    )

    top_cols = st.columns(4)
    with top_cols[0]:
        render_metric_card("Overall Score", f"{breakdown.overall_score}/100", "Composite resume quality score")
    with top_cols[1]:
        render_metric_card("Category", breakdown.category_prediction, "Predicted resume role")
    with top_cols[2]:
        render_metric_card("Confidence", f"{breakdown.confidence_percent:.1f}%", "Model prediction confidence")
    with top_cols[3]:
        render_metric_card("JD Match", f"{breakdown.jd_match_percent:.1f}%", "Resume-to-job-description fit")

    metric_cols = st.columns(3)
    with metric_cols[0]:
        st.metric("Skills Match", f"{breakdown.skills_score}/40", delta=f"{len(detected_skills)} skills detected")
    with metric_cols[1]:
        st.metric("Experience Score", f"{breakdown.experience_score}/20", delta=f"{breakdown.experience_years} years")
    with metric_cols[2]:
        st.metric("ATS Score", f"{breakdown.ats_score}/10", delta="Format and keyword quality")

    st.markdown("### Resume Overview")
    overview_cols = st.columns(2)
    with overview_cols[0]:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("**Extracted Resume Text**")
        st.text_area("", value=resume_text, height=340, label_visibility="collapsed")
        st.markdown('</div>', unsafe_allow_html=True)
    with overview_cols[1]:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("**Detected Skills**")
        st.write(format_list(detected_skills) if detected_skills else "No skills detected")
        st.markdown("**Missing Skills**")
        st.write(format_list(breakdown.missing_skills))
        st.markdown("**Strengths**")
        st.write("\n".join(f"- {item}" for item in breakdown.strengths) or "None")
        st.markdown("**Weaknesses**")
        st.write("\n".join(f"- {item}" for item in breakdown.weaknesses) or "None")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### Resume Score Dashboard")
    score_cols = st.columns(3)
    score_cols[0].progress(min(1.0, breakdown.overall_score / 100))
    score_cols[1].progress(min(1.0, breakdown.skills_score / 40))
    score_cols[2].progress(min(1.0, breakdown.ats_score / 10))

    if job_description_text.strip():
        st.markdown("### Job Description Match")
        if jd_result:
            jd_cols = st.columns(3)
            with jd_cols[0]:
                render_metric_card("Match Percentage", f"{jd_result['match_percent']:.1f}%", "Resume alignment with JD skills")
            with jd_cols[1]:
                render_metric_card("Hiring Recommendation", jd_result["recommendation"], "Auto-generated recommendation")
            with jd_cols[2]:
                render_metric_card("Missing Skills", str(len(breakdown.missing_keywords)), "Keywords not found in resume")

            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown("**Missing Keywords**")
            st.write(format_list(jd_result["missing_keywords"]))
            st.markdown("**Improvement Suggestions**")
            st.write("\n".join(f"- {item}" for item in breakdown.suggestions) or "None")
            st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("### Final Output")
    st.success(
        f"Overall Score: {breakdown.overall_score}/100 | Category Prediction: {breakdown.category_prediction} | Confidence: {breakdown.confidence_percent:.2f}%"
    )

    st.markdown("**Suggested Improvements**")
    st.write("\n".join(f"- {item}" for item in breakdown.suggestions) or "None")


if __name__ == "__main__":
    main()
