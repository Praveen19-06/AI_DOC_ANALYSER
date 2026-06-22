"""Resume scoring and JD matching logic."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .skill_extractor import ROLE_REQUIREMENTS, extract_skills, match_skills_to_role


SECTION_HEADERS = [
    "summary",
    "profile",
    "professional summary",
    "education",
    "experience",
    "work experience",
    "projects",
    "skills",
    "certifications",
]


CERTIFICATION_KEYWORDS = ["certification", "certified", "aws certified", "azure certified", "google cloud certified", "security+", "pmp", "scrum"]


JOB_ROLE_TEMPLATES: dict[str, list[str]] = ROLE_REQUIREMENTS


@dataclass(slots=True)
class ScoreBreakdown:
    overall_score: int
    skills_score: int
    experience_score: int
    education_score: int
    structure_score: int
    projects_score: int
    ats_score: int
    category_prediction: str
    confidence_percent: float
    detected_skills: list[str]
    missing_skills: list[str]
    missing_keywords: list[str]
    strengths: list[str]
    weaknesses: list[str]
    suggestions: list[str]
    experience_years: float
    jd_match_percent: float


def detect_years_experience(text: str) -> float:
    """Extract an approximate years-of-experience signal from resume text."""

    patterns = [
        r"(\d+(?:\.\d+)?)\+?\s*years?\s+of\s+experience",
        r"experience\s+of\s+(\d+(?:\.\d+)?)\s+years?",
        r"(\d+(?:\.\d+)?)\s+years?\s+experience",
        r"(\d+)\+\s*years?",
    ]

    matches: list[float] = []
    for pattern in patterns:
        for found in re.findall(pattern, text.lower()):
            try:
                matches.append(float(found))
            except ValueError:
                continue

    return max(matches) if matches else 0.0


def score_experience(text: str) -> tuple[int, float]:
    """Score experience based on years detected in the resume."""

    years = detect_years_experience(text)
    if years >= 8:
        return 20, years
    if years >= 5:
        return 16, years
    if years >= 3:
        return 12, years
    if years >= 1:
        return 8, years
    if years > 0:
        return 4, years
    return 0, years


def score_education(text: str) -> int:
    """Reward relevant academic credentials and certifications."""

    lowered = text.lower()
    score = 0

    degree_keywords = ["bachelor", "b.sc", "btech", "b.tech", "master", "m.sc", "mtech", "m.tech", "phd", "mba", "associate"]
    certification_hits = sum(1 for keyword in CERTIFICATION_KEYWORDS if keyword in lowered)

    if any(keyword in lowered for keyword in degree_keywords):
        score += 6
    if certification_hits:
        score += min(4, certification_hits * 2)

    return min(10, score)


def score_structure(text: str) -> int:
    """Check whether the resume has standard ATS-friendly sections."""

    lowered = text.lower()
    hits = sum(1 for header in SECTION_HEADERS if header in lowered)
    return min(10, hits * 2)


def score_projects(text: str) -> int:
    """Count project references and linked technologies."""

    lowered = text.lower()
    project_mentions = len(re.findall(r"\bproject[s]?\b", lowered))
    tech_mentions = len(re.findall(r"\b(python|java|react|aws|docker|kubernetes|tensorflow|pytorch|sql|node\.js)\b", lowered))

    score = 0
    if project_mentions >= 3:
        score += 6
    elif project_mentions >= 1:
        score += 4
    if tech_mentions >= 5:
        score += 4
    elif tech_mentions >= 2:
        score += 2

    return min(10, score)


def score_ats(text: str) -> int:
    """Estimate ATS compatibility based on formatting and metadata signals."""

    lowered = text.lower()
    score = 0

    contact_patterns = [
        r"\b\d{10}\b",
        r"@",
        r"linkedin\.com",
        r"github\.com",
        r"\b[a-z0-9_.+-]+@[a-z0-9-]+\.[a-z0-9-.]+\b",
    ]
    if any(re.search(pattern, lowered) for pattern in contact_patterns):
        score += 3

    if score_structure(text) >= 6:
        score += 3

    word_count = len(text.split())
    if 200 <= word_count <= 1800:
        score += 2

    if len(re.findall(r"\b\w+\b", text)) > 0:
        score += 2

    return min(10, score)


def score_skills(text: str, role: str) -> tuple[int, list[str], list[str], float]:
    """Score skills against a role template and also return missing items."""

    detected_skills = extract_skills(text)
    role_match_percent, missing_skills = match_skills_to_role(detected_skills, role)
    skills_score = round((role_match_percent / 100) * 40)
    return skills_score, detected_skills, missing_skills, role_match_percent


def compare_resume_with_jd(resume_text: str, job_description: str) -> dict[str, object]:
    """Compare a resume against a job description."""

    resume_skills = {skill.lower() for skill in extract_skills(resume_text)}
    jd_skills = set(extract_skills(job_description))
    jd_tokens = set(re.findall(r"\b[a-zA-Z][a-zA-Z0-9.+#/-]{1,}\b", job_description.lower()))
    overlapping_keywords = sorted(resume_skills & jd_skills)
    missing_keywords = sorted(keyword for keyword in jd_tokens if keyword not in resume_skills and len(keyword) > 2)

    if jd_skills:
        match_percent = round((len(overlapping_keywords) / len(jd_skills)) * 100, 2)
    else:
        match_percent = 0.0

    if match_percent >= 85:
        recommendation = "Excellent Match"
    elif match_percent >= 70:
        recommendation = "Good Match"
    elif match_percent >= 50:
        recommendation = "Moderate Match"
    else:
        recommendation = "Poor Match"

    return {
        "match_percent": match_percent,
        "missing_keywords": missing_keywords[:25],
        "missing_skills": sorted(set(missing_keywords[:15]) - resume_skills),
        "recommendation": recommendation,
        "overlap_keywords": overlapping_keywords,
    }


def build_score_breakdown(
    resume_text: str,
    category_prediction: str,
    confidence_percent: float,
    jd_text: str | None = None,
) -> ScoreBreakdown:
    """Compute the full 100-point scorecard for a resume."""

    skills_score, detected_skills, missing_skills, skill_match_percent = score_skills(resume_text, category_prediction if category_prediction in JOB_ROLE_TEMPLATES else "Full Stack Developer")
    experience_score, years = score_experience(resume_text)
    education_score = score_education(resume_text)
    structure_score = score_structure(resume_text)
    projects_score = score_projects(resume_text)
    ats_score = score_ats(resume_text)

    jd_match_percent = 0.0
    jd_missing_keywords: list[str] = []
    if jd_text:
        jd_match = compare_resume_with_jd(resume_text, jd_text)
        jd_match_percent = float(jd_match["match_percent"])
        jd_missing_keywords = list(jd_match["missing_keywords"])

    overall = int(skills_score + experience_score + education_score + structure_score + projects_score + ats_score)

    strengths: list[str] = []
    weaknesses: list[str] = []
    suggestions: list[str] = []

    if skills_score >= 25:
        strengths.append("Strong skill alignment with the target role")
    else:
        weaknesses.append("Skills coverage is below the ideal role template")
        suggestions.append("Add more role-specific technical skills and tools")

    if experience_score >= 12:
        strengths.append("Experience section has solid seniority signals")
    else:
        weaknesses.append("Experience signals are limited or not explicit")
        suggestions.append("State years of experience clearly and add impact bullets")

    if education_score >= 6:
        strengths.append("Education or certifications are visible")
    else:
        weaknesses.append("Education/certification details could be stronger")
        suggestions.append("Add degrees, certifications, or relevant coursework")

    if structure_score >= 6:
        strengths.append("Resume has recognizable ATS-friendly sections")
    else:
        weaknesses.append("Section structure is incomplete for ATS parsing")
        suggestions.append("Include summary, skills, experience, education, and projects sections")

    if projects_score >= 6:
        strengths.append("Projects section shows practical work")
    else:
        suggestions.append("Add more measurable projects and technologies used")

    if ats_score >= 6:
        strengths.append("ATS compatibility looks acceptable")
    else:
        suggestions.append("Improve formatting, contact details, and section headers")

    if jd_text and jd_missing_keywords:
        suggestions.append("Close the JD gap by aligning keywords and skills to the target role")

    return ScoreBreakdown(
        overall_score=max(0, min(100, overall)),
        skills_score=skills_score,
        experience_score=experience_score,
        education_score=education_score,
        structure_score=structure_score,
        projects_score=projects_score,
        ats_score=ats_score,
        category_prediction=category_prediction,
        confidence_percent=round(confidence_percent, 2),
        detected_skills=detected_skills,
        missing_skills=missing_skills,
        missing_keywords=jd_missing_keywords,
        strengths=strengths,
        weaknesses=weaknesses,
        suggestions=suggestions,
        experience_years=round(years, 2),
        jd_match_percent=round(jd_match_percent, 2),
    )
