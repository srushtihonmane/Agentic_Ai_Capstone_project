"""AI Job Application Command Centre — Streamlit UI.

The UI and the agents are two clients of the same SQLite database: the board
reads/writes it directly, the agents reach it through their tools. The chat
panel streams LangGraph node updates live, so you can watch the supervisor
route and the kit specialists fan out in parallel.

Run:  streamlit run app.py
"""
import json
import uuid
from datetime import date

import pandas as pd
import streamlit as st

from src import db, profile, rag
from src.config import MODEL_FAST, MODEL_MAIN, USER_RESUME_PATH, groq_key_present, resume_path
from src.job_match import rank_jobs
from src.job_sources import SOURCES, adzuna_configured, portal_links, safe_url, search, source_from_url

st.set_page_config(page_title="Job Application Command Centre", page_icon="🎯", layout="wide")

STATUS_BADGES = {
    "saved": "🔖 saved", "applied": "📨 applied", "oa": "🧪 oa",
    "interview": "🎙️ interview", "offer": "🏆 offer", "rejected": "❌ rejected",
}
NODE_LABELS = {
    "supervisor": "🧭 Supervisor — routed the request",
    "jd_parser": "📄 JD Parser — posting parsed, tracked & indexed",
    "resume_analyst": "🧬 Resume Analyst — fit report ready",
    "outreach": "✉️ Outreach — messages drafted",
    "interview_prep": "🎯 Interview Prep — notes ready",
    "aggregator": "📦 Aggregator — kit assembled & saved",
    "tracker_agent": "🗂️ Tracker — thinking / using tools",
    "tracker_tools": "🔧 Tracker tools — database updated",
    "job_scout": "🔎 Job Scout — live openings found & ranked",
    "assistant": "💬 Assistant — replying",
}


@st.cache_resource(show_spinner="Compiling the agent graph ...")
def get_graph():
    # Cached across reruns so the InMemorySaver checkpointer (conversation
    # memory) survives Streamlit's script re-execution.
    from src.graph import build_graph

    return build_graph()


def init_state():
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = uuid.uuid4().hex
    if "chat" not in st.session_state:
        st.session_state.chat = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "job_results" not in st.session_state:
        st.session_state.job_results = None


def run_agents(prompt: str) -> str:
    graph = get_graph()
    cfg = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.status("Agents working ...", expanded=True) as status:
        seen_parallel = False
        for update in graph.stream({"messages": [("user", prompt)]}, config=cfg, stream_mode="updates"):
            for node, payload in update.items():
                if node == "supervisor" and isinstance(payload, dict):
                    route = payload.get("route", "?")
                    status.write(f"🧭 Supervisor — route: `{route}`" + (" (parallel kit fan-out)" if payload.get("mode") == "kit" else ""))
                    if payload.get("mode") == "kit":
                        seen_parallel = True
                else:
                    status.write(NODE_LABELS.get(node, f"• {node}"))
        status.update(label="Done" + (" — 3 specialists ran in parallel" if seen_parallel else ""), state="complete", expanded=False)
    state = graph.get_state(cfg).values
    if state.get("job_results"):  # chat searches also fill the Find Jobs tab
        st.session_state.job_results = state["job_results"]
    msg = state["messages"][-1]
    return msg.content if isinstance(msg.content, str) else str(msg.content)


def safe_run(prompt: str) -> str:
    try:
        return run_agents(prompt)
    except Exception as exc:  # rate limits / network — keep the app alive
        return f"⚠️ Agent run failed: `{exc}`\n\nGroq free-tier rate limits are the usual cause — wait a few seconds and retry."


def prepare_kit(app_id: int) -> None:
    """Run the kit flow from outside the chat tab; the exchange still shows up in the chat."""
    prompt = f"Prepare the full application kit for #{app_id}"
    answer = safe_run(prompt)
    st.session_state.chat += [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    # Kept in session state, not a toast: a toast can vanish in the rerun that follows.
    st.session_state.kit_notice = {"app_id": app_id, "error": answer if answer.startswith("⚠️") else None}


def plain(text: str) -> str:
    """Escape markdown in third-party posting text."""
    return "".join("\\" + c if c in "\\`*_[]<>#|~$:" else c for c in text)


def kpi_row():
    stats = db.get_stats()
    by = stats["by_status"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tracked applications", stats["total"])
    c2.metric("In process (OA + interview)", by.get("interview", 0) + by.get("oa", 0))
    c3.metric("Offers", by.get("offer", 0))
    c4.metric("Deadlines ≤ 7 days", len(stats["due_soon"]))


# ------------------------------------------------------------------- sidebar
init_state()
with st.sidebar:
    st.title("🎯 Command Centre")
    st.caption("A multi-agent HQ for your job hunt: track, parse, tailor, reach out, prepare.")

    if not groq_key_present():
        st.error("`GROQ_API_KEY` missing. Copy `.env.example` to `.env`, paste your free key from console.groq.com, restart.")
        st.stop()
    st.success("Groq connected", icon="⚡")

    if USER_RESUME_PATH.exists():
        st.info("Using your uploaded resume", icon="📄")
    elif resume_path().exists():
        st.warning("Using the **sample** resume. Upload yours before applying anywhere.", icon="📄")
    else:
        st.warning(f"Resume missing at `{resume_path()}`", icon="📄")
    with st.expander("Upload my resume"):
        upload = st.file_uploader("PDF, Markdown or text", type=["pdf", "md", "txt"])
        if upload and st.button("Use this resume", use_container_width=True):
            try:
                profile.save_resume(upload.name, upload.getvalue())
                st.toast(f"Resume saved and indexed: {rag.ingest_resume()} chunks")
                st.rerun()
            except Exception as exc:
                st.error(f"Couldn't use that file: {exc}")

    col_a, col_b = st.columns(2)
    if col_a.button("Rebuild resume index", use_container_width=True):
        n = rag.ingest_resume()
        st.toast(f"Resume re-indexed: {n} chunks")
    if col_b.button("New conversation", use_container_width=True):
        st.session_state.thread_id = uuid.uuid4().hex
        st.session_state.chat = []
        st.rerun()

    st.divider()
    st.caption(f"Router: `{MODEL_FAST}`\n\nSpecialists: `{MODEL_MAIN}`\n\nEmbeddings: local MiniLM (Chroma)")

# -------------------------------------------------------------------- header
st.title("AI Job Application Command Centre")
kpi_row()
tab_chat, tab_find, tab_board, tab_kits, tab_details = st.tabs(
    ["💬 Command Chat", "🔎 Find Jobs", "📋 Applications Board", "📦 Kits & Artifacts", "🪪 My Details"]
)

# ---------------------------------------------------------------------- chat
with tab_chat:
    qa1, qa2, qa3 = st.columns(3)
    if qa1.button("📅 What's due this week?", use_container_width=True):
        st.session_state.pending_prompt = "What deadlines do I have in the next 7 days?"
    if qa2.button("📊 Show my pipeline stats", use_container_width=True):
        st.session_state.pending_prompt = "Show my application stats."
    if qa3.button("🤖 What can you do?", use_container_width=True):
        st.session_state.pending_prompt = "What can you do?"

    history = st.container(height=420)
    with history:
        if not st.session_state.chat:
            st.caption(
                "Try: paste a job description and say **“track this and prepare the full application kit”** — "
                "then watch the agents fan out in parallel. Or ask *“how well does my resume fit …?”*"
            )
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])

    prompt = st.chat_input("Paste a JD, ask for a kit, update a status, ask anything ...")
    if st.session_state.pending_prompt and not prompt:
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

    if prompt:
        st.session_state.chat.append({"role": "user", "content": prompt})
        with history:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                answer = safe_run(prompt)
                st.markdown(answer)
        st.session_state.chat.append({"role": "assistant", "content": answer})
        st.rerun()  # refresh KPIs/board with whatever the agents changed

# ----------------------------------------------------------------- find jobs
with tab_find:
    with st.form("job-search"):
        c1, c2, c3 = st.columns([3, 2, 1], vertical_alignment="bottom")
        q = c1.text_input("Role or skill", placeholder="python intern, data analyst, backend ...")
        loc = c2.text_input("Location", value="India")
        go = c3.form_submit_button("Search", type="primary", use_container_width=True)
        available = [s for s in SOURCES if s != "Adzuna" or adzuna_configured()]
        c4, c5 = st.columns([3, 1], vertical_alignment="bottom")
        chosen_sources = c4.multiselect("Sources", available, default=available)
        remote_ok = c5.checkbox("Include remote", value=True)
    if not adzuna_configured():
        st.caption("Add free Adzuna keys to `.env` to search many more portals at once (see `.env.example`).")
    if go and not q.strip():
        st.warning("Type a role or skill first.")
    elif go:
        with st.spinner("Searching job sources ..."):
            found, warnings = search(q, loc, remote_ok, chosen_sources)
            ranked = rank_jobs(found, rag.resume_full_text(), q)
        st.session_state.job_results = {"query": q, "location": loc, "jobs": ranked[:50], "total": len(ranked), "warnings": warnings}

    results = st.session_state.job_results
    if results:
        st.markdown(f"**{results['total']} openings** for “{plain(results['query'])}” in {plain(results['location'] or 'any location')}"
                    + (" — showing the best 50" if results["total"] > 50 else ""))
        if results["warnings"]:
            st.caption("Couldn't reach: " + "; ".join(results["warnings"]))
        st.caption("Search the same thing on portals that have no public API. Found one you like? Add it below.")
        links = portal_links(results["query"], results["location"])
        for col, (name, url) in zip(st.columns(len(links)), links.items()):
            col.link_button(name, url, use_container_width=True)

        saved_urls = {a["apply_url"] for a in db.list_applications() if a.get("apply_url")}
        for i, job in enumerate(results["jobs"]):
            total = len(job["skills_have"]) + len(job["skills_missing"])
            fit = f"{len(job['skills_have'])}/{total} skills" if total else "no skills listed"
            with st.expander(f"**{plain(job['title'])}** — {plain(job['company'])} · {plain(job['location'][:60])} · {fit}"):
                facts = [job["job_type"], job["salary"], f"posted {job['posted']}" if job["posted"] else None, f"via {job['source']}"]
                st.caption(plain(" · ".join(f for f in facts if f)))
                if job["skills_have"]:
                    st.markdown("**On your resume:** " + ", ".join(job["skills_have"]))
                if job["skills_missing"]:
                    st.markdown("**Not on your resume:** " + ", ".join(job["skills_missing"]))
                if job["partial"]:
                    st.caption("This source only gives a snippet. For a good kit, paste the full description in the form below using the same link.")
                b1, b2 = st.columns(2)
                b1.link_button("View posting", job["url"], use_container_width=True)
                if job["apply_url"] in saved_urls:
                    b2.button("Saved ✓", key=f"saved-{i}", disabled=True, use_container_width=True)
                elif b2.button("Save to board", key=f"save-{i}", type="primary", use_container_width=True):
                    app_id, created = db.save_job(job)
                    st.toast(f"Saved as #{app_id}" if created else f"Already tracked as #{app_id}")
                    st.rerun()
                st.text(job["description"][:1500] + (" ..." if len(job["description"]) > 1500 else ""))

    with st.expander("➕ Add a job from LinkedIn, Naukri, Indeed or anywhere else"):
        with st.form("add-job", clear_on_submit=True):
            a1, a2, a3 = st.columns(3)
            company = a1.text_input("Company")
            role = a2.text_input("Role")
            job_loc = a3.text_input("Job location")
            link = st.text_input("Link to the posting")
            jd = st.text_area("Job description (copy it from the posting)", height=160)
            if st.form_submit_button("Add to board", type="primary"):
                if not company.strip() or not role.strip():
                    st.error("Company and role are both needed.")
                elif link.strip() and not safe_url(link):
                    st.error("The link must start with http:// or https://")
                else:
                    app_id, created = db.save_job({
                        "company": company.strip(), "title": role.strip(), "location": job_loc.strip(),
                        "url": safe_url(link), "description": jd.strip(), "source": source_from_url(link),
                    })
                    st.success(f"Added as #{app_id}." if created else f"Already tracked as #{app_id}; details refreshed.")

# --------------------------------------------------------------------- board
with tab_board:
    statuses = ["all"] + db.STATUSES
    chosen = st.pills("Filter by status", statuses, default="all", selection_mode="single")
    rows = db.list_applications(status=None if chosen in (None, "all") else chosen)
    if not rows:
        st.info("Nothing here yet — paste a JD in the chat or run `python -m src.setup_demo`.")
    else:
        df = pd.DataFrame(rows)[["id", "company", "role", "status", "deadline", "applied_date", "source", "location"]]
        df["status"] = df["status"].map(lambda s: STATUS_BADGES.get(s, s))
        event = st.dataframe(
            df, use_container_width=True, hide_index=True,
            on_select="rerun", selection_mode="single-row",
        )
        sel = event.selection.rows if event and event.selection else []
        if sel:
            row = rows[[r["id"] for r in rows].index(int(df.iloc[sel[0]]["id"]))]
            st.subheader(f"#{row['id']} — {row['role']} @ {row['company']}")
            left, right = st.columns([2, 1])
            with left:
                if row.get("jd_json"):
                    posting = json.loads(row["jd_json"])
                    st.markdown(f"**Summary:** {posting.get('summary', '—')}")
                    st.markdown("**Must-have:** " + (", ".join(posting.get("must_have_skills", [])) or "—"))
                    st.markdown("**ATS keywords:** " + (", ".join(posting.get("ats_keywords", [])) or "—"))
                elif row.get("jd_raw"):
                    st.text(row["jd_raw"][:800] + (" ..." if len(row["jd_raw"]) > 800 else ""))
                else:
                    st.caption("No job description stored — paste the posting in chat, or in Find Jobs → Add a job.")
                if row.get("notes"):
                    st.markdown(f"**Notes:** {row['notes']}")
                arts = db.list_artifacts(row["id"])
                if arts:
                    st.markdown("**Artifacts:** " + ", ".join(f"`{a['kind']}`" for a in arts))
            with right:
                new_status = st.selectbox("Status", db.STATUSES, index=db.STATUSES.index(row["status"]))
                new_deadline = st.text_input("Deadline (YYYY-MM-DD)", value=row.get("deadline") or "")
                if st.button("Save changes", type="primary", use_container_width=True):
                    db.update_application(row["id"], status=new_status, deadline=new_deadline or None)
                    st.toast(f"Updated #{row['id']}")
                    st.rerun()


            st.markdown("#### Apply")
            notice = st.session_state.get("kit_notice")
            if notice and notice["app_id"] == row["id"]:
                if notice["error"]:
                    st.error(notice["error"])
                else:
                    st.success("Kit ready. Open it in the **📦 Kits & Artifacts** tab.")
            details = profile.load_profile()
            has_kit = any(a["kind"] == "kit" for a in arts)
            s1, s2, s3 = st.columns(3)
            if s1.button("1 · Rebuild kit" if has_kit else "1 · Prepare kit", use_container_width=True,
                         help="Resume fit, recruiter messages and interview prep"):
                prepare_kit(row["id"])
                st.rerun()
            if safe_url(row.get("apply_url")):
                s2.link_button("2 · Open application page", row["apply_url"], use_container_width=True)
            else:
                s2.button("2 · No link stored", disabled=True, use_container_width=True)
            if row["status"] != "saved":
                s3.button(f"Applied {row.get('applied_date') or ''} ✓", disabled=True, use_container_width=True)
            elif s3.button("3 · I submitted it", type="primary", use_container_width=True):
                db.update_application(row["id"], status="applied", applied_date=date.today().isoformat())
                st.toast(f"#{row['id']} marked as applied")
                st.rerun()
            if any(details.values()):
                with st.expander("Copy my details into the form"):
                    for key, label in profile.FIELDS.items():
                        if details[key]:
                            st.caption(label)
                            st.code(details[key], language=None)
            else:
                st.caption("Fill in **My Details** once and they'll be here to copy into every application form.")

# ---------------------------------------------------------------------- kits
with tab_kits:
    arts = db.list_artifacts()
    if not arts:
        st.info("No artifacts yet. Ask for a **full application kit** in the chat — the aggregator saves everything here.")
    else:
        apps = {a["id"]: a for a in db.list_applications()}
        for art in arts:
            app = apps.get(art["application_id"], {})
            title = f"{art['kind']} — {app.get('company', '?')} / {app.get('role', '?')} ({art['created_at']})"
            with st.expander(title):
                st.download_button(
                    "Download markdown", art["content"],
                    file_name=f"{art['kind']}_{app.get('company', 'app')}.md",
                    key=f"dl-{art['id']}",
                )
                st.markdown(art["content"])

# ------------------------------------------------------------------- details
with tab_details:
    st.caption("Kept only on this machine, in `storage/profile.json`. Never sent to the AI models or to any job site. Don't store passwords here.")
    current = profile.load_profile()
    with st.form("my-details"):
        cols = st.columns(2)
        values = {key: cols[n % 2].text_input(label, value=current[key]) for n, (key, label) in enumerate(profile.FIELDS.items())}
        if st.form_submit_button("Save details", type="primary"):
            profile.save_profile(values)
            st.toast("Details saved")
            st.rerun()
