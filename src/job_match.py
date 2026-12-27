"""Deterministic ranking of found jobs against the resume — zero tokens.

Hundreds of postings can come back from one search, so an LLM call per job is
out of the question on a free tier. We look for known skills in each posting
and check them against the resume with the same matcher as the ATS scorer. The
full LLM analysis runs only for the jobs the user picks.
"""
import re

from src.ats import keyword_coverage
from src.job_sources import query_terms
from src.skills import SKILL_LIST

_SENIOR = re.compile(r"\b(senior|sr|staff|principal|lead|manager|director|head|architect|vp|president)\b", re.IGNORECASE)


def score_job(job: dict, resume_text: str, query: str = "") -> dict:
    """Adds: skills_have, skills_missing, fit_pct (None if the JD names no known skill), rank."""
    wanted = keyword_coverage(f"{job['title']} {job['description']}", SKILL_LIST)["present"]
    cov = keyword_coverage(resume_text, wanted)
    terms = query_terms(query)
    title = job["title"].lower()
    in_title = sum(1 for t in terms if re.search(rf"(?<![a-z0-9]){re.escape(t)}", title)) / len(terms) if terms else 0
    # Fewer than 3 skills is weak evidence (1/1 = "100%"), so damp the ranking, not the displayed number.
    skill = (cov["coverage_pct"] / 100) * min(1, len(wanted) / 3)
    # This app serves students and new grads: senior roles sink unless asked for by name.
    senior = 0.4 if _SENIOR.search(title) and not _SENIOR.search(query) else 0
    return {**job, "skills_have": cov["present"], "skills_missing": cov["missing"],
            "fit_pct": cov["coverage_pct"] if wanted else None,
            "rank": round(0.6 * skill + 0.4 * in_title - senior, 4)}


def rank_jobs(jobs: list[dict], resume_text: str, query: str = "") -> list[dict]:
    scored = [score_job(j, resume_text, query) for j in jobs]
    return sorted(scored, key=lambda j: (j["rank"], j["posted"] or ""), reverse=True)
