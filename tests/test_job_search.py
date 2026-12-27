"""Offline tests: python -m pytest tests  (no network, no API keys)."""
import sqlite3

import pytest
import requests

from src import db, job_sources as js, profile
from src.agents import jd_parser, supervisor
from src.agents.job_scout import results_markdown
from src.graph import PARALLEL_SPECIALISTS, after_jd_parser, build_graph, route_from_supervisor
from src.job_match import rank_jobs, score_job
from src.schemas import JobPosting, RouteDecision


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "app.db")
    js._cache.clear()
    return tmp_path


def job(title="Python Intern", location="Pune", desc="python sql", **kw):
    url = kw.pop("url", "https://x.test/1")
    return js._job("Lever", title, kw.pop("company", "Acme"), location, url, desc, **kw)


def test_parsers_normalise_each_source():
    gh = js.parse_greenhouse("G", {"jobs": [{"title": "SWE", "location": {"name": "Remote - India"}, "absolute_url": "https://g.test/1",
                                             "content": "&lt;p&gt;Know &lt;b&gt;SQL&lt;/b&gt; &amp;amp; Python&lt;/p&gt;", "first_published": "2026-01-02T00:00"}]})[0]
    assert (gh["description"], gh["remote"], gh["posted"]) == ("Know SQL & Python", True, "2026-01-02")
    lv = js.parse_lever("L", [{"text": "SWE", "categories": {"location": "Pune", "commitment": "Intern"}, "hostedUrl": "https://l.test/1",
                              "applyUrl": "https://l.test/1/apply", "descriptionPlain": "Hi", "createdAt": 0,
                              "lists": [{"text": "Needs", "content": "<li>SQL</li>"}]}])[0]
    assert lv["apply_url"].endswith("/apply") and "- SQL" in lv["description"] and lv["job_type"] == "Intern"
    ash = js.parse_ashby("A", {"jobs": [{"title": "Hidden", "isListed": False}, {"title": "SWE", "location": "Bengaluru", "jobUrl": "https://a.test/1"}]})
    assert [j["title"] for j in ash] == ["SWE"]
    ad = js.parse_adzuna({"results": [{"title": "<strong>Python</strong> Dev", "redirect_url": "https://z.test", "salary_min": 1, "salary_max": 2, "salary_is_predicted": "1"}]})[0]
    assert ad["title"] == "Python Dev" and ad["salary"] is None and ad["partial"]


def test_intern_does_not_match_internal():
    terms = js.query_terms("Python internships")
    assert terms == ["python", "intern"]
    assert js.matches_query(job("Python Intern"), terms)
    assert js.matches_query(job("Python Developer", job_type="Internship"), terms)
    assert not js.matches_query(job("Internal Tools Engineer, Python"), terms)


def test_skills_match_in_description_but_role_words_need_the_title():
    backend = job("Backend Engineer", desc="We use Python. You will work with an analyst.")
    assert js.matches_query(backend, js.query_terms("python"))
    assert js.matches_query(backend, js.query_terms("python backend"))
    assert not js.matches_query(backend, js.query_terms("analyst"))


def test_senior_roles_rank_lower_unless_requested():
    jobs = [job("Senior Python Engineer"), job("Python Engineer", desc="python kotlin", url="https://x.test/2")]
    assert rank_jobs(jobs, "python sql", "python")[0]["title"] == "Python Engineer"
    assert rank_jobs(jobs, "python sql", "senior python")[0]["title"] == "Senior Python Engineer"


def test_location_rules():
    assert js.matches_location(job(location="Bengaluru"), "bangalore", True)
    assert js.matches_location(job(location="Hyderabad"), "India", True)
    assert not js.matches_location(job(location="Indianapolis"), "India", True)
    assert js.matches_location(job(location="Worldwide", remote=True), "India", True)
    assert not js.matches_location(job(location="USA", remote=True), "India", True)
    assert not js.matches_location(job(location="Pune", remote=True), "Pune", False)


def test_unsafe_links_are_dropped():
    assert js.safe_url("javascript:alert(1)") == "" and js.safe_url("https://ok.test/a")
    assert js.source_from_url("https://www.linkedin.com/jobs/view/1") == "linkedin"


def test_one_dead_source_is_a_warning_without_leaking_keys(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "sekret")
    monkeypatch.setattr(js, "load_boards", lambda: [{"company": "Good"}, {"company": "Bad"}])
    monkeypatch.setattr(js, "fetch_board", lambda b: [job(), job()] if b["company"] == "Good" else 1 / 0)
    resp = requests.Response()
    resp.status_code, resp.url = 401, "https://api.adzuna.com/?app_key=sekret"
    monkeypatch.setattr(requests, "get", lambda *a, **k: resp)
    jobs, warnings = js.search("python intern", "Pune", sources=["Company boards", "Adzuna"])
    assert len(jobs) == 1  # duplicate collapsed
    assert warnings == ["Bad: ZeroDivisionError", "Adzuna: HTTP 401"]


def test_remotive_is_fetched_once_and_cached(store, monkeypatch):
    calls = []
    monkeypatch.setattr(js, "STORAGE_DIR", store)
    monkeypatch.setattr(js, "REMOTIVE_CACHE", store / "r.json")
    monkeypatch.setattr(js, "_get", lambda url, **p: calls.append(url) or {"jobs": []})
    js.fetch_remotive(), js.fetch_remotive()
    assert len(calls) == 1


def test_ranking_prefers_resume_match():
    good, bad = job(desc="python sql docker"), job(desc="kotlin swift flutter", url="https://x.test/2")
    ranked = rank_jobs([bad, good], "I know Python, SQL and Docker", "python intern")
    assert ranked[0]["url"] == good["url"] and ranked[0]["fit_pct"] == 100
    assert score_job(job("Chef", desc="cook"), "python")["fit_pct"] is None


def test_results_table_survives_hostile_titles():
    row = score_job(job("Dev | [click](https://evil.test) <b>"), "python")
    line = next(l for l in results_markdown([row], "python", "Pune", []).splitlines() if "Acme" in l)
    assert line.count("|") == 6 and "](https://evil.test" not in line


def test_save_job_dedupes_and_keeps_status():
    app_id, created = db.save_job(job())
    db.update_application(app_id, status="applied")
    again, created2 = db.save_job(job(desc="python sql and a much longer description"))
    row = db.get_application(app_id)
    assert created and not created2 and again == app_id
    assert row["status"] == "applied" and "longer" in row["jd_raw"]
    assert db.save_job(job("Other role", url="https://x.test/2"))[1]
    # no link: a different job must not be treated as the same one
    assert db.save_job({"company": "B", "title": "R1"})[1] and db.save_job({"company": "B", "title": "R2"})[1]


def test_old_database_gains_apply_url(store):
    with sqlite3.connect(store / "app.db") as conn:
        conn.execute("CREATE TABLE applications (id INTEGER PRIMARY KEY, company TEXT, role TEXT, status TEXT, created_at TEXT)")
        conn.execute("INSERT INTO applications VALUES (1,'Old','Role','saved',NULL)")
    assert db.get_application(1)["apply_url"] is None


def test_kit_for_saved_job_parses_stored_jd_into_same_row(monkeypatch):
    app_id, _ = db.save_job(job())
    monkeypatch.setattr(supervisor, "decide_route", lambda *a: pytest.fail("button command must not need the LLM"))
    msg = type("M", (), {"content": f"Prepare the full application kit for #{app_id}", "type": "human"})()
    state = supervisor.supervisor_node({"messages": [msg]})
    assert route_from_supervisor(state) == "jd_parser" and state["application_id"] == app_id

    monkeypatch.setattr(jd_parser, "parse_jd", lambda text: JobPosting(company="ACME Inc", role="Intern", must_have_skills=["python"]))
    monkeypatch.setattr(jd_parser.rag, "index_job", lambda *a: None)
    out = jd_parser.jd_parser_node(state)
    assert out["application_id"] == app_id and out["job"]["company"] == "Acme"
    assert len(db.list_applications()) == 1
    assert after_jd_parser({**state, **out}) == PARALLEL_SPECIALISTS
    # second time round the parse is stored, so it goes straight to the specialists
    assert route_from_supervisor(supervisor.supervisor_node({"messages": [msg]})) == PARALLEL_SPECIALISTS


def test_tracker_message_about_saved_job_is_not_parsed(monkeypatch):
    app_id, _ = db.save_job(job())
    monkeypatch.setattr(supervisor, "decide_route", lambda *a: RouteDecision(route="tracker", job_hint="acme"))
    msg = type("M", (), {"content": f"mark #{app_id} as applied", "type": "human"})()
    assert route_from_supervisor(supervisor.supervisor_node({"messages": [msg]})) == "tracker_agent"


def test_graph_routes_job_search():
    assert route_from_supervisor({"route": "job_search"}) == "job_scout"
    assert "job_scout" in build_graph().get_graph().nodes


def test_profile_and_resume_upload(store, monkeypatch):
    monkeypatch.setattr(profile, "STORAGE_DIR", store)
    monkeypatch.setattr(profile, "PROFILE_PATH", store / "p.json")
    monkeypatch.setattr(profile, "USER_RESUME_PATH", store / "resume.md")
    assert not any(profile.load_profile().values())
    profile.save_profile({"name": " Asha ", "password": "no"})
    assert profile.load_profile()["name"] == "Asha" and "password" not in profile.load_profile()
    with pytest.raises(ValueError):
        profile.save_resume("r.txt", b"short")
    assert profile.save_resume("r.md", b"## Skills\n" + b"python " * 30) > 100


def test_chat_search_runs_through_the_real_graph(monkeypatch):
    from src.agents import job_scout
    from src.schemas import JobSearchRequest

    monkeypatch.setattr(supervisor, "decide_route", lambda *a: RouteDecision(route="job_search"))
    monkeypatch.setattr(job_scout, "llm_fast", lambda: None)
    monkeypatch.setattr(job_scout, "structured_call", lambda *a: JobSearchRequest(query="python intern", location=None))
    monkeypatch.setattr(job_scout, "search", lambda q, loc, remote: ([job()], []))
    state = build_graph().invoke({"messages": [("user", "find python internships")]}, config={"configurable": {"thread_id": "t"}})
    assert state["job_results"]["location"] == "India" and state["job_results"]["total"] == 1
    assert "linkedin.com/jobs/search" in state["messages"][-1].content


def test_invented_claims_are_flagged():
    from src.agents.resume_analyst import render_report
    from src.grounding import unsupported_figures, unsupported_skills
    from src.schemas import BulletRewrite, ResumeFitReport

    resume = "Wrote tests with 85% coverage. Served 1,200+ students. Cut p95 latency by 40%. 7M-row logs. Python."
    assert unsupported_figures("Python tests, 85% coverage, 1200 students, 40 % faster p95, 7M rows", resume) == []
    assert unsupported_figures("90% coverage, 10k+ records", resume) == ["90%", "10k"]
    assert unsupported_skills("Python and Java", resume) == ["java"]

    report = ResumeFitReport(fit_score=50, bullet_rewrites=[
        BulletRewrite(original="Wrote tests", improved="Wrote tests with 90% coverage", why="x"),
        BulletRewrite(original="Built a bot", improved="Built a bot for 1,200 students", why="x"),
        BulletRewrite(original="NEW", improved="Build a Java service", why="x")])
    md = render_report({"role": "r", "company": "c"}, report, {"coverage_pct": 0, "present": [], "missing": []}, resume)
    assert md.count("Not backed by your resume: 90%") == 1 and "elsewhere on your resume: 1,200" in md and "Project idea (not done yet)" in md


def test_parallel_specialists_share_one_chroma_client(store, monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor

    from src import rag

    made = []
    monkeypatch.setattr(rag, "_client", None)
    monkeypatch.setattr(rag, "CHROMA_DIR", store / "chroma")
    monkeypatch.setattr(rag.chromadb, "PersistentClient", lambda path: time.sleep(0.05) or made.append(path) or object())
    with ThreadPoolExecutor(3) as pool:
        clients = list(pool.map(lambda _: rag.client(), range(3)))
    assert len(made) == 1 and len(set(map(id, clients))) == 1
