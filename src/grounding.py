"""Deterministic check for claims the resume does not support.

Prompts forbid inventing experience, but models still do it ("90% coverage",
"10k+ records daily"). The user sends this text to employers, so figures and
skills that appear nowhere in the source text are flagged for them to check.
It is a safety net, not proof: an invented claim without a figure or a known
skill passes unnoticed.
"""
import re

from src.ats import keyword_coverage
from src.skills import SKILL_LIST

# digits not glued to a word, so 'S3' and 'p95' are names rather than figures
_FIGURE = re.compile(r"(?<![A-Za-z0-9.,])\d[\d,]*(?:\.\d+)?\s?(?:%|[kKmM]\b)?")


def _figures(text: str) -> dict[str, str]:
    """normalised figure -> as written; '7M', '1,200' and '40 %' compare by value and unit."""
    return {re.sub(r"[,\s]", "", m).lower(): m.strip().rstrip(",") for m in _FIGURE.findall(text)}


def unsupported_figures(text: str, *sources: str) -> list[str]:
    known = _figures("\n".join(sources))
    return [raw for value, raw in _figures(text).items() if value not in known]


def unsupported_skills(text: str, *sources: str, extra: list[str] | None = None) -> list[str]:
    """`extra` adds this job's own skill names, which the general list may not know."""
    names = {n.lower(): n for n in SKILL_LIST + (extra or [])}
    used = keyword_coverage(text, list(names.values()))["present"]
    return keyword_coverage("\n".join(sources), used)["missing"]
