"""Job discovery over official, public job APIs.

Three kinds of source, all normalised to one `Job` dict:
  - company boards (Greenhouse / Lever / Ashby) listed in data/company_boards.json
  - Remotive, a remote-jobs feed (no key; terms: credit them, link back, ~4 fetches/day)
  - Adzuna, a multi-portal aggregator (free key, optional)

LinkedIn, Naukri, Indeed, Internshala etc. are deliberately NOT fetched: they
offer no job-search API to individuals, and LinkedIn's User Agreement (8.2)
bans bots and scraping. For those, `portal_links` builds search URLs that the
user opens in their own logged-in browser.
"""
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from html.parser import HTMLParser
from urllib.parse import quote, quote_plus, urlparse

import requests

from src.config import DATA_DIR, STORAGE_DIR
from src.skills import SKILL_LIST

BOARDS_PATH = DATA_DIR / "company_boards.json"
REMOTIVE_CACHE = STORAGE_DIR / "remotive_cache.json"
REMOTIVE_TTL = 6 * 3600   # Remotive asks for at most ~4 fetches a day
BOARD_TTL = 30 * 60
TIMEOUT = 20

_cache: dict[str, tuple[float, list]] = {}
_remotive_lock = threading.Lock()


# --------------------------------------------------------------------- helpers

class _Text(HTMLParser):
    _BLOCK = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "tr"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self._BLOCK:
            self.parts.append("\n- " if tag == "li" else "\n")

    def handle_endtag(self, tag):
        if tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _Text()
    parser.feed(html or "")
    parser.close()
    text = re.sub(r"[ \t\xa0]+", " ", "".join(parser.parts))
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def safe_url(url: str | None) -> str:
    """Only http(s) links are ever stored or rendered; anything else becomes ''."""
    url = (url or "").strip()
    try:
        parsed = urlparse(url)
    except ValueError:
        return ""
    return url if parsed.scheme in ("http", "https") and parsed.netloc else ""


def _job(source, title, company, location, url, description, *, apply_url=None,
         remote=False, salary=None, posted=None, job_type=None, partial=False) -> dict:
    return {
        "source": source, "title": (title or "").strip(), "company": (company or "").strip(),
        "location": (location or "").strip(), "remote": bool(remote),
        "url": safe_url(url), "apply_url": safe_url(apply_url) or safe_url(url),
        "description": description or "", "salary": salary or None,
        "posted": (posted or "")[:10] or None, "job_type": job_type or "",
        "partial": partial,  # True -> the source only gives a snippet of the JD
    }


def _get(url: str, **params):
    resp = requests.get(url, params=params or None, timeout=TIMEOUT, headers={"Accept": "application/json"})
    resp.raise_for_status()
    return resp.json()


# -------------------------------------------------------------------- fetchers

def load_boards() -> list[dict]:
    return json.loads(BOARDS_PATH.read_text(encoding="utf-8")) if BOARDS_PATH.exists() else []


def parse_greenhouse(company: str, data: dict) -> list[dict]:
    out = []
    for j in data.get("jobs", []):
        loc = (j.get("location") or {}).get("name") or ""
        # Greenhouse returns entity-escaped HTML, so unescape before stripping tags.
        out.append(_job("Greenhouse", j.get("title"), company, loc, j.get("absolute_url"),
                        html_to_text(unescape(j.get("content") or "")),
                        remote="remote" in loc.lower(), posted=j.get("first_published") or j.get("updated_at")))
    return out


def parse_lever(company: str, data: list) -> list[dict]:
    out = []
    for j in data:
        cats = j.get("categories") or {}
        locs = cats.get("allLocations") or [cats.get("location") or ""]
        lists = "\n\n".join(f"{s.get('text', '')}\n{html_to_text(s.get('content', ''))}" for s in j.get("lists") or [])
        created = j.get("createdAt")
        posted = time.strftime("%Y-%m-%d", time.gmtime(created / 1000)) if created else None
        pay = j.get("salaryRange") or {}
        salary = f"{pay.get('currency', '')} {pay['min']:,}–{pay['max']:,}".strip() if pay.get("min") and pay.get("max") else None
        body = "\n\n".join(p for p in (j.get("descriptionPlain"), lists, j.get("additionalPlain")) if p)
        out.append(_job("Lever", j.get("text"), company, ", ".join(filter(None, locs)), j.get("hostedUrl"), body,
                        apply_url=j.get("applyUrl"), remote=j.get("workplaceType") == "remote",
                        salary=salary, posted=posted, job_type=cats.get("commitment")))
    return out


def parse_ashby(company: str, data: dict) -> list[dict]:
    out = []
    for j in data.get("jobs", []):
        if not j.get("isListed", True):
            continue
        locs = [j.get("location") or ""] + [s.get("location") or "" for s in j.get("secondaryLocations") or []]
        country = ((j.get("address") or {}).get("postalAddress") or {}).get("addressCountry") or ""
        if country and country.lower() not in " ".join(locs).lower():
            locs.append(country)
        out.append(_job("Ashby", j.get("title"), company, ", ".join(filter(None, locs)), j.get("jobUrl"),
                        j.get("descriptionPlain"), apply_url=j.get("applyUrl"),
                        remote=j.get("workplaceType") == "Remote",
                        posted=j.get("publishedAt"), job_type=j.get("employmentType")))
    return out


def fetch_board(board: dict) -> list[dict]:
    token = quote(board["token"], safe="")
    key = f"{board['ats']}:{token}"
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < BOARD_TTL:
        return hit[1]
    if board["ats"] == "greenhouse":
        jobs = parse_greenhouse(board["company"], _get(f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs", content="true"))
    elif board["ats"] == "lever":
        jobs = parse_lever(board["company"], _get(f"https://api.lever.co/v0/postings/{token}", mode="json"))
    elif board["ats"] == "ashby":
        jobs = parse_ashby(board["company"], _get(f"https://api.ashbyhq.com/posting-api/job-board/{token}"))
    else:
        raise ValueError(f"unknown ats '{board['ats']}' (use greenhouse, lever or ashby)")
    _cache[key] = (time.time(), jobs)
    return jobs


def parse_remotive(data: dict) -> list[dict]:
    return [
        _job("Remotive", j.get("title"), j.get("company_name"), j.get("candidate_required_location"), j.get("url"),
             html_to_text(j.get("description")), remote=True, salary=j.get("salary"),
             posted=j.get("publication_date"), job_type=(j.get("job_type") or "").replace("_", " "))
        for j in data.get("jobs", [])
    ]


def fetch_remotive() -> list[dict]:
    """Whole feed, cached on disk so app restarts don't break Remotive's fetch limit."""
    with _remotive_lock:
        if REMOTIVE_CACHE.exists() and time.time() - REMOTIVE_CACHE.stat().st_mtime < REMOTIVE_TTL:
            return parse_remotive(json.loads(REMOTIVE_CACHE.read_text(encoding="utf-8")))
        data = _get("https://remotive.com/api/remote-jobs")
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        REMOTIVE_CACHE.write_text(json.dumps(data), encoding="utf-8")
        return parse_remotive(data)


def adzuna_configured() -> bool:
    return bool(os.getenv("ADZUNA_APP_ID") and os.getenv("ADZUNA_APP_KEY"))


def parse_adzuna(data: dict) -> list[dict]:
    out = []
    for j in data.get("results", []):
        lo, hi = j.get("salary_min"), j.get("salary_max")
        # Adzuna flags its own guesses; never show those as the advertised pay.
        salary = f"{lo:,.0f}–{hi:,.0f}" if lo and hi and str(j.get("salary_is_predicted")) != "1" else None
        out.append(_job("Adzuna", html_to_text(j.get("title")), (j.get("company") or {}).get("display_name"),
                        ", ".join(reversed((j.get("location") or {}).get("area") or []))
                        or (j.get("location") or {}).get("display_name"),
                        j.get("redirect_url"), html_to_text(j.get("description")), salary=salary,
                        posted=j.get("created"), job_type=(j.get("contract_time") or "").replace("_", " "), partial=True))
    return out


def fetch_adzuna(query: str, location: str) -> list[dict]:
    country = re.sub(r"[^a-z]", "", os.getenv("ADZUNA_COUNTRY", "in").lower()) or "in"
    params = {"app_id": os.environ["ADZUNA_APP_ID"], "app_key": os.environ["ADZUNA_APP_KEY"],
              "results_per_page": 50, "what": query}
    if location and location.lower() not in ("india", "remote", "anywhere"):
        params["where"] = location
    return parse_adzuna(_get(f"https://api.adzuna.com/v1/api/jobs/{country}/search/1", **params))


# ------------------------------------------------------------------- filtering

_ALIASES = [{"bengaluru", "bangalore"}, {"mumbai", "bombay"}, {"gurugram", "gurgaon"},
            {"delhi", "new delhi"}, {"chennai", "madras"}, {"kolkata", "calcutta"}]
_INDIA = {"india", "ind", "bengaluru", "bangalore", "mumbai", "pune", "hyderabad", "delhi", "gurugram", "gurgaon",
          "noida", "chennai", "kolkata", "ahmedabad", "jaipur", "kochi", "indore", "coimbatore"}
_GLOBAL = ("worldwide", "anywhere", "global")
_STOP = {"a", "an", "the", "for", "in", "at", "of", "and", "or", "job", "jobs", "role", "roles", "position", "opening", "openings"}


def _has(word: str, text: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", text) is not None


def query_terms(query: str) -> list[str]:
    words = re.findall(r"[a-z0-9+#.]+", (query or "").lower())
    words = [w.strip(".") if w.endswith(".") else w for w in words]
    return list(dict.fromkeys("intern" if w in ("intern", "interns", "internship", "internships") else w
                              for w in words if w and w not in _STOP))


def matches_query(job: dict, terms: list[str]) -> bool:
    """Every term must appear; role words ('backend', 'analyst') need one hit in the title.

    A skill ('python') may appear only in the description: few titles name one.

    'intern' must be in the title or job type — descriptions mention interns
    (and 'internal', 'international') far too often to be a signal.
    """
    title = job["title"].lower()
    header = f"{title} {job['job_type'].lower()}"
    if "intern" in terms and not re.search(r"\bintern(s|ship|ships)?\b", header):
        return False
    rest = [t for t in terms if t != "intern"]
    if not rest:
        return True
    text = f"{title} {job['description'].lower()}"
    role_words = [t for t in rest if t not in SKILL_LIST]
    if role_words and "intern" not in terms and not any(_has(t, title) for t in role_words):
        return False
    return all(_has(t, text) for t in rest)


def matches_location(job: dict, location: str, include_remote: bool) -> bool:
    want = (location or "").strip().lower()
    have = job["location"].lower()
    if want in ("remote", "anywhere"):
        return job["remote"]
    if job["remote"] and include_remote and (not have or have.strip() == "remote" or any(g in have for g in _GLOBAL)):
        return True  # genuinely open to anyone; "Remote - USA" does not qualify
    if not want:
        return include_remote or not job["remote"]
    names = {want}
    for group in _ALIASES:
        if want in group:
            names |= group
    if want == "india":
        names |= _INDIA
    if not any(_has(n, have) for n in names):
        return False
    return include_remote or not job["remote"]


SOURCES = ["Company boards", "Remotive", "Adzuna"]


def search(query: str, location: str = "", include_remote: bool = True,
           sources: list[str] | None = None) -> tuple[list[dict], list[str]]:
    """Query every enabled source in parallel. Returns (jobs, warnings).

    One dead board never sinks the search; it becomes a warning instead.
    """
    sources = SOURCES if sources is None else sources
    tasks = []
    if "Company boards" in sources:
        tasks += [(b["company"], lambda b=b: fetch_board(b)) for b in load_boards()]
    if "Remotive" in sources and include_remote:
        tasks.append(("Remotive", fetch_remotive))
    if "Adzuna" in sources and adzuna_configured():
        tasks.append(("Adzuna", lambda: fetch_adzuna(query, location)))

    def run(task):
        name, fn = task
        try:
            return fn(), None
        except requests.HTTPError as exc:  # str(exc) would leak the Adzuna key from the URL
            return [], f"{name}: HTTP {exc.response.status_code}"
        except Exception as exc:
            return [], f"{name}: {type(exc).__name__}"

    terms = query_terms(query)
    jobs, warnings, seen = [], [], set()
    if not tasks:
        return jobs, warnings
    with ThreadPoolExecutor(max_workers=8) as pool:
        for found, warning in pool.map(run, tasks):
            if warning:
                warnings.append(warning)
            for job in found:
                key = (job["company"].lower(), job["title"].lower(), job["location"].lower())
                if key in seen or not job["url"] or not job["title"]:
                    continue
                # Adzuna already filtered server-side, and its snippets are too short to re-check.
                if job["source"] != "Adzuna" and not (
                    matches_query(job, terms) and matches_location(job, location, include_remote)
                ):
                    continue
                seen.add(key)
                jobs.append(job)
    return jobs, warnings


# ------------------------------------------------- portals without a usable API

def portal_links(query: str, location: str = "") -> dict[str, str]:
    q, loc = quote_plus(query), quote_plus(location)
    slug = quote(re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-"))
    loc_slug = quote(re.sub(r"[^a-z0-9]+", "-", location.lower()).strip("-"))
    return {
        "LinkedIn": f"https://www.linkedin.com/jobs/search/?keywords={q}&location={loc}",
        "Naukri": f"https://www.naukri.com/{slug}-jobs" + (f"-in-{loc_slug}" if loc_slug else ""),
        "Indeed": f"https://in.indeed.com/jobs?q={q}&l={loc}",
        "Internshala": f"https://internshala.com/internships/keywords-{quote(query)}/",
        "Google Jobs": f"https://www.google.com/search?q={quote_plus(f'{query} jobs {location}'.strip())}&udm=8",
    }


_PORTALS = {"linkedin": "linkedin", "naukri": "naukri", "indeed": "indeed", "internshala": "internshala",
            "wellfound": "wellfound", "glassdoor": "glassdoor", "greenhouse": "greenhouse", "lever": "lever",
            "ashbyhq": "ashby"}


def source_from_url(url: str) -> str:
    host = (urlparse(url).hostname or "").lower() if safe_url(url) else ""
    return next((name for part, name in _PORTALS.items() if part in host.split(".")), "portal")
