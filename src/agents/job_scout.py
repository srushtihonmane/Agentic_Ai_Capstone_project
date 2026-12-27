"""Job Scout agent — finds live openings and ranks them against the resume.

One small LLM call turns the request into search parameters; fetching,
filtering and ranking are plain Python. Results also go into graph state so
the UI can show them in the Find Jobs tab.
"""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src import rag
from src.config import llm_fast, structured_call
from src.job_match import rank_jobs
from src.job_sources import portal_links, search
from src.schemas import JobSearchRequest

SYSTEM = """Turn the user's request into job-search parameters.
- query: 1-4 words, only the role and at most one key skill, plus "intern" if they want an internship. No location, no filler.
- location: city or country if stated, "Remote" if they want only remote work, otherwise null.
- include_remote: false only if the user rules remote work out.
Examples:
"find me python internships in bangalore" -> query="python intern", location="Bangalore", include_remote=true
"any remote data analyst openings?" -> query="data analyst", location="Remote", include_remote=true
"search backend jobs in pune, no remote" -> query="backend", location="Pune", include_remote=false"""

DEFAULT_LOCATION = "India"
SHOWN = 8


def _cell(text: str) -> str:
    """Posting text is third-party: keep it from breaking the table or forming links."""
    for ch in "\\|[]<>`*_":
        text = text.replace(ch, " ")
    return " ".join(text.split())


def results_markdown(jobs: list[dict], query: str, location: str, warnings: list[str]) -> str:
    links = " · ".join(f"[{name}]({url})" for name, url in portal_links(query, location).items())
    if jobs:
        lines = [f"**{len(jobs)} live openings for “{query}” in {location}**, best resume match first:", "",
                 "| Role | Company | Location | Skills you have | Source |", "|---|---|---|---|---|"]
        for j in jobs[:SHOWN]:
            total = len(j["skills_have"]) + len(j["skills_missing"])
            fit = f"{len(j['skills_have'])}/{total}" if total else "—"
            url = j["url"].replace("(", "%28").replace(")", "%29").replace("|", "%7C")
            lines.append(f"| [{_cell(j['title'])}]({url}) | {_cell(j['company'])} | {_cell(j['location'])[:60]} | {fit} | {j['source']} |")
        lines += ["", "Open the **🔎 Find Jobs** tab to save any of these and prepare an application."]
    else:
        lines = [f"No openings for “{query}” in {location} on the connected sources. Try a broader role name."]
    lines += ["", f"Same search on other portals: {links}"]
    if warnings:
        lines += ["", f"*Couldn't reach: {'; '.join(warnings)}*"]
    return "\n".join(lines)


def job_scout_node(state: dict) -> dict:
    req = structured_call(
        llm_fast(), JobSearchRequest,
        [SystemMessage(content=SYSTEM), HumanMessage(content=state["messages"][-1].content)],
    )
    location = req.location or DEFAULT_LOCATION
    jobs, warnings = search(req.query, location, req.include_remote)
    jobs = rank_jobs(jobs, rag.resume_full_text(), req.query)
    return {
        "job_results": {"query": req.query, "location": location, "include_remote": req.include_remote,
                        "jobs": jobs[:50], "total": len(jobs), "warnings": warnings},
        "messages": [AIMessage(content=results_markdown(jobs, req.query, location, warnings))],
    }
