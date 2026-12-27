"""Outreach agent — recruiter-facing messages personalized from JD + resume.

Free-form markdown (no schema): message drafting benefits from a little
temperature, and the output is copied by a human, not parsed by code.
"""
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src import rag
from src.config import llm_main
from src.grounding import unsupported_figures, unsupported_skills

SYSTEM = """You draft job-search outreach for a student. Personalize using ONLY the resume excerpts and job details provided — never invent experience, names, or mutual connections.
Every claim about the candidate (project, number, tool, result) must appear in the excerpts, with numbers copied exactly and attached to the same project. If the excerpts don't say it, leave it out. Copy their year of study and degree exactly. Do not upgrade facts: no "led", "production-grade", "expert" or "extensive" unless the excerpts say so. A skill the job wants but the excerpts lack must not be presented as theirs. Never state availability, relocation, or start dates for them: write [confirm your availability] if it matters.
Tone: confident, specific, zero clichés ("I hope this finds you well", "esteemed organization" are banned). Every message must reference one concrete, relevant thing the candidate has built.
Produce exactly these sections in markdown:
### LinkedIn DM to recruiter
(under 90 words, ends with a clear ask)
### Referral request to an employee
(under 120 words, makes it easy to say yes — mention you'll send resume + JD link)
### Cold email
(subject line + under 150 words body)
### Follow-up nudge
(2 sentences, for one week later)"""


def outreach_node(state: dict) -> dict:
    job = state["job"] or {}
    skills = ", ".join((job.get("must_have_skills") or [])[:8])
    chunks = rag.search_resume(skills or f"{job.get('role', '')} projects experience", k=8)

    user = "\n\n".join(
        [
            f"JOB: {job.get('role')} at {job.get('company')}"
            + (f" ({job.get('location')})" if job.get("location") else ""),
            f"Job summary: {job.get('summary', 'n/a')}",
            f"Key skills they want: {skills or 'n/a'}",
            "CANDIDATE RESUME EXCERPTS\n" + "\n".join(f"- {c}" for c in chunks),
        ]
    )
    draft = llm_main(temperature=0.2).invoke([SystemMessage(content=SYSTEM), HumanMessage(content=user)]).content

    md = f"## Outreach drafts — {job.get('role')} @ {job.get('company')}\n\n{draft}"
    odd = unsupported_figures(draft, rag.resume_full_text(), state.get("jd_text") or "", str(job))
    # "15-minute call" is an ask, not a claim about the candidate.
    odd = [f for f in odd if not re.search(rf"{re.escape(f)}\W{{0,2}}min", draft)]
    odd += unsupported_skills(draft, rag.resume_full_text(), extra=job.get("must_have_skills"))
    if odd:
        md += f"\n\n⚠️ *Check before sending. Not on your resume: {', '.join(odd)}. Make sure the drafts don't claim them as yours.*"
    out = {"outreach_drafts": md}
    if state.get("mode") == "single":
        out["messages"] = [AIMessage(content=md)]
    return out
