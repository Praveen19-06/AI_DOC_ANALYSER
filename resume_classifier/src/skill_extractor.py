"""Skill extraction and role requirement matching."""

from __future__ import annotations

import re
from collections import OrderedDict
from typing import Iterable


SKILL_LIBRARY: dict[str, list[str]] = {
    "Programming": ["python", "java", "c++", "javascript", "typescript", "c#", "sql", "go", "rust"],
    "Frontend": ["react", "angular", "vue", "html", "css", "sass", "next.js", "redux", "tailwind"],
    "Backend": ["node.js", "express", "spring boot", "django", "flask", "fastapi", "rest api", "graphql"],
    "Data": ["machine learning", "deep learning", "nlp", "data analysis", "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "power bi", "tableau"],
    "DevOps": ["docker", "kubernetes", "aws", "azure", "gcp", "linux", "git", "jenkins", "terraform", "ci/cd"],
    "Security": ["cyber security", "penetration testing", "siem", "splunk", "iam", "owasp", "vulnerability assessment"],
    "Mobile": ["android", "ios", "flutter", "react native", "kotlin", "swift"],
    "Design": ["ui/ux", "figma", "adobe xd", "wireframing", "prototyping", "user research"],
}


ROLE_REQUIREMENTS: dict[str, list[str]] = {
    "Data Science": ["python", "sql", "pandas", "numpy", "machine learning", "data analysis", "tableau", "power bi", "statistics"],
    "Machine Learning": ["python", "machine learning", "deep learning", "tensorflow", "pytorch", "scikit-learn", "nlp", "statistics"],
    "Full Stack Developer": ["javascript", "typescript", "react", "node.js", "express", "sql", "git", "rest api"],
    "Frontend Developer": ["javascript", "typescript", "react", "angular", "html", "css", "redux", "tailwind"],
    "Backend Developer": ["python", "java", "node.js", "django", "flask", "spring boot", "sql", "rest api"],
    "DevOps Engineer": ["docker", "kubernetes", "aws", "linux", "terraform", "jenkins", "ci/cd", "git"],
    "Cloud Engineer": ["aws", "azure", "gcp", "terraform", "docker", "kubernetes", "linux", "networking"],
    "Cyber Security": ["cyber security", "owasp", "siem", "splunk", "iam", "penetration testing", "risk management"],
    "Mobile App Developer": ["android", "ios", "flutter", "react native", "kotlin", "swift"],
    "UI/UX Designer": ["figma", "adobe xd", "wireframing", "prototyping", "user research", "ui/ux"],
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def extract_skills(text: str, limit: int | None = None) -> list[str]:
    """Find technical skills in resume text while preserving first-seen order."""

    normalized_text = _normalize(text)
    found: OrderedDict[str, None] = OrderedDict()

    for skills in SKILL_LIBRARY.values():
        for skill in skills:
            pattern = re.escape(skill.lower())
            if re.search(rf"\b{pattern}\b", normalized_text):
                found[skill] = None

    extracted = list(found.keys())
    if limit is not None:
        return extracted[:limit]
    return extracted


def get_role_requirements(role: str) -> list[str]:
    """Return the canonical skill list for a job role."""

    return ROLE_REQUIREMENTS.get(role, [])


def match_skills_to_role(extracted_skills: Iterable[str], role: str) -> tuple[float, list[str]]:
    """Compute how well a resume matches a role's skill template."""

    required = [skill.lower() for skill in get_role_requirements(role)]
    resume_skills = {skill.lower() for skill in extracted_skills}
    matched = [skill for skill in required if skill in resume_skills]
    missing = [skill for skill in required if skill not in resume_skills]

    if not required:
        return 0.0, []

    score = round((len(matched) / len(required)) * 100, 2)
    return score, missing


def detect_role_from_text(text: str) -> tuple[str, float]:
    """Choose the best-matching role template based on skill overlap."""

    skills = extract_skills(text)
    best_role = "Unknown"
    best_score = 0.0

    for role in ROLE_REQUIREMENTS:
        score, _ = match_skills_to_role(skills, role)
        if score > best_score:
            best_role = role
            best_score = score

    return best_role, best_score
