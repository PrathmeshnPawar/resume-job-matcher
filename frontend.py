import html
import os

import httpx
import pandas as pd
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8002")
PAGE_SIZE = 5  # the backend returns at most 5 jobs per page

st.set_page_config(page_title="JobFit", page_icon="📄", layout="wide", initial_sidebar_state="collapsed")

# Visual language: a recruiter marking up a resume.
# Yellow highlighter = the job asks for it and your resume has it.
# Red wavy underline = the job asks for it and your resume doesn't.
st.markdown(
    """
<style>
:root {
  --desk: #EDF0F2;
  --paper: #FFFFFF;
  --ink: #1D2A3A;
  --ink-muted: #5B6776;
  --rule: #D5DAE0;
  --highlight: #FFE45C;
  --red-pen: #C2372B;
  --strong: #2F7D4A;
  --partial: #B7791F;
}

header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.5rem; max-width: 1120px; }

/* Shared marks */
mark.has {
  background: linear-gradient(transparent 12%, var(--highlight) 12%, var(--highlight) 88%, transparent 88%);
  color: var(--ink);
  padding: 0 .2em;
  border-radius: 2px;
}
.miss {
  text-decoration: underline wavy var(--red-pen);
  text-decoration-thickness: 1.5px;
  text-underline-offset: 4px;
}

/* Landing */
.brand { font-weight: 800; font-size: 1.05rem; letter-spacing: -.01em; margin: 0 0 3.5rem; }
.hero h1 {
  font-size: clamp(2.3rem, 5vw, 3.6rem);
  line-height: 1.04;
  letter-spacing: -.035em;
  font-weight: 800;
  margin: 0 0 1.25rem;
  max-width: 13ch;
  padding: 0;
}
.hero .lede { font-size: 1.12rem; line-height: 1.55; color: var(--ink-muted); max-width: 38ch; margin: 0 0 2.5rem; }
.sample {
  background: var(--paper);
  border: 1px solid var(--rule);
  border-radius: 6px;
  padding: 1.4rem 1.5rem 1.2rem;
  max-width: 460px;
  box-shadow: 0 1px 0 var(--rule), 0 18px 32px -24px rgba(29, 42, 58, .45);
  transform: rotate(-1.2deg);
}
.sample-head { display: flex; justify-content: space-between; align-items: baseline; margin: 0 0 .9rem; }
.sample-head span { color: var(--ink-muted); font-size: .9rem; }
.sample-head b { font-size: 1.6rem; font-weight: 800; font-variant-numeric: tabular-nums; }
.sample p.body { font-size: 1rem; line-height: 1.85; margin: 0 0 1rem; }
.legend { font-size: .82rem; color: var(--ink-muted); border-top: 1px solid var(--rule); padding-top: .8rem; margin: 0; line-height: 1.7; }

.st-key-auth {
  background: var(--paper);
  border: 1px solid var(--rule);
  border-radius: 6px;
  padding: 1.75rem 1.75rem 1.25rem;
  margin-top: 4.6rem;
}
.st-key-auth h2 { font-size: 1.35rem; font-weight: 700; padding: 0 0 .25rem; }

/* App */
.topbar-brand { font-weight: 800; font-size: 1.25rem; letter-spacing: -.01em; margin: 0; }
.topbar-user { color: var(--ink-muted); font-size: .9rem; text-align: right; margin: 0; }

.st-key-resume, .st-key-search {
  background: var(--paper);
  border: 1px solid var(--rule);
  border-radius: 6px;
  padding: 1.1rem 1.25rem .4rem;
}

.job { border-top: 1px solid var(--rule); padding-top: 1.4rem; }
.job h3 { font-size: 1.3rem; font-weight: 700; letter-spacing: -.015em; margin: 0 0 .2rem; padding: 0; }
.job .where { color: var(--ink-muted); margin: 0 0 .75rem; }
.job .desc { line-height: 1.6; max-width: 72ch; margin: 0; }

.fit {
  display: flex; gap: 1.25rem; align-items: center;
  background: var(--paper); border: 1px solid var(--rule); border-radius: 6px;
  padding: 1rem 1.25rem; margin: .5rem 0 .9rem;
}
.fit .num { font-size: 3rem; font-weight: 800; line-height: 1; letter-spacing: -.04em; font-variant-numeric: tabular-nums; }
.fit .num small { font-size: 1.4rem; font-weight: 700; }
.fit .meta { flex: 1; }
.fit .band { font-weight: 700; margin: 0 0 .45rem; }
.meter { height: 6px; background: var(--desk); border-radius: 3px; overflow: hidden; }
.meter i { display: block; height: 100%; }
.fit.strong .band { color: var(--strong); }  .fit.strong .meter i { background: var(--strong); }
.fit.partial .band { color: var(--partial); } .fit.partial .meter i { background: var(--partial); }
.fit.weak .band { color: var(--red-pen); }    .fit.weak .meter i { background: var(--red-pen); }

.marks { line-height: 2.1; margin: 0 0 .2rem; }
.marks .k { color: var(--ink-muted); margin-right: .5rem; }
.marks mark, .marks .miss { margin-right: .55rem; }

@media (max-width: 640px) {
  .block-container { padding-top: 1.5rem; }
  .brand { margin-bottom: 1.5rem; }
  .hero .lede { margin-bottom: 1rem; }
  .sample { display: none; }
  .st-key-auth { margin-top: 0; padding: 1.25rem 1.1rem .75rem; }
  .topbar-user { text-align: left; }
  .fit .num { font-size: 2.4rem; }
}

.review-score { font-size: 2.4rem; font-weight: 800; letter-spacing: -.03em; line-height: 1; margin: .25rem 0 1rem; }
.review-score small { font-size: 1rem; font-weight: 500; color: var(--ink-muted); }
</style>
""",
    unsafe_allow_html=True,
)

# --- State ---
DEFAULTS = {
    "token": None,
    "user_email": None,
    "jobs": None,
    "page": 0,
    "query": None,
    "matches": {},
    "review": None,
    "history": None,
    "notice": None,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def esc(value) -> str:
    return html.escape(str(value or ""))


# --- Backend calls ---
FRIENDLY_ERRORS = {
    "Email already registered": "An account with this email already exists. Sign in instead.",
    "Incorrect email or password": "That email and password don't match an account.",
}


def sign_out(notice=None):
    for k, v in DEFAULTS.items():
        st.session_state[k] = v.copy() if isinstance(v, dict) else v
    st.session_state.notice = notice
    st.rerun()


def api(method, path, timeout=30.0, **kwargs):
    """Call the backend. Returns (data, error_message)."""
    headers = kwargs.pop("headers", {})
    if st.session_state.token:
        headers["Authorization"] = f"Bearer {st.session_state.token}"
    try:
        with httpx.Client(trust_env=False, timeout=timeout) as client:
            res = client.request(method, f"{BACKEND_URL}{path}", headers=headers, **kwargs)
    except httpx.TimeoutException:
        return None, "The server took too long to answer. If it was idle it may still be starting up; try again in a minute."
    except httpx.HTTPError:
        return None, "Can't reach the server. Check your connection and try again."

    if res.status_code == 401 and st.session_state.token:
        sign_out("Your session expired. Sign in again to continue.")

    if res.is_success:
        return res.json(), None

    try:
        detail = res.json().get("detail")
    except Exception:
        detail = None
    if isinstance(detail, list):  # FastAPI validation errors
        detail = "; ".join(d.get("msg", "") for d in detail)
    if not detail:
        detail = f"Something went wrong on the server ({res.status_code}). Try again."
    return None, FRIENDLY_ERRORS.get(detail, detail)


def start_session(email, token):
    st.session_state.token = token
    st.session_state.user_email = email
    st.session_state.notice = None
    st.rerun()


# --- Landing / sign in ---
def landing():
    left, right = st.columns([1.25, 1], gap="large")

    with left:
        st.markdown(
            """
<div class="hero">
  <p class="brand">JobFit</p>
  <h1>Read your resume the way a recruiter will.</h1>
  <p class="lede">Search live job listings, add your resume once, and see which of each job's skills it covers and which it leaves out.</p>
  <div class="sample" role="img" aria-label="Example: a resume checked against a backend developer job, scoring 72 percent">
    <p class="sample-head"><span>Example: Backend Developer, Pune</span><b>72%</b></p>
    <p class="body">Built REST APIs in <mark class="has">Python</mark> and <mark class="has">FastAPI</mark>
      on <mark class="has">PostgreSQL</mark>, shipped with <mark class="has">Docker</mark>.
      The job also asks for <span class="miss">Kubernetes</span> and <span class="miss">AWS</span>.</p>
    <p class="legend"><mark class="has">Highlighted</mark> on your resume<br>
      <span class="miss">Underlined</span> asked for, not found</p>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    with right:
        with st.container(key="auth"):
            if st.session_state.notice:
                st.info(st.session_state.notice)
            sign_in_tab, create_tab = st.tabs(["Sign in", "Create account"])

            with sign_in_tab:
                with st.form("sign_in", border=False):
                    email = st.text_input("Email", key="login_email", autocomplete="email")
                    password = st.text_input("Password", type="password", key="login_pass", autocomplete="current-password")
                    submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
                if submitted:
                    email = email.strip()
                    if not email or not password:
                        st.error("Enter your email and password.")
                    else:
                        with st.spinner("Signing in…"):
                            data, err = api("POST", "/login", data={"username": email, "password": password})
                        if err:
                            st.error(err)
                        else:
                            start_session(email, data["access_token"])

            with create_tab:
                with st.form("create_account", border=False):
                    new_email = st.text_input("Email", key="signup_email", autocomplete="email")
                    new_pass = st.text_input(
                        "Password", type="password", key="signup_pass",
                        autocomplete="new-password", help="At least 8 characters.",
                    )
                    created = st.form_submit_button("Create account", type="primary", use_container_width=True)
                if created:
                    new_email = new_email.strip()
                    if "@" not in new_email or "." not in new_email.split("@")[-1]:
                        st.error("Enter a valid email address.")
                    elif len(new_pass) < 8:
                        st.error("Use a password with at least 8 characters.")
                    else:
                        with st.spinner("Creating your account…"):
                            data, err = api("POST", "/register", json={"email": new_email, "password": new_pass})
                        if err:
                            st.error(err)
                        else:
                            start_session(new_email, data["access_token"])


# --- Results rendering ---
def fit_band(score):
    if score >= 75:
        return "strong", "Strong fit"
    if score >= 50:
        return "partial", "Partial fit"
    return "weak", "Weak fit"


def render_match(result):
    score = float(result.get("match_percentage") or 0)
    band, label = fit_band(score)
    has = result.get("matched_skills") or []
    missing = result.get("missing_skills") or []

    has_html = " ".join(f'<mark class="has">{esc(s)}</mark>' for s in has) or "none of the listed skills"
    miss_html = " ".join(f'<span class="miss">{esc(s)}</span>' for s in missing) or "nothing from the listed skills"

    st.markdown(
        f"""
<div class="fit {band}">
  <div class="num">{score:.0f}<small>%</small></div>
  <div class="meta">
    <p class="band">{label}</p>
    <div class="meter" role="img" aria-label="Match score {score:.0f} percent"><i style="width:{min(score, 100):.0f}%"></i></div>
  </div>
</div>
<p class="marks"><span class="k">On your resume:</span>{has_html}</p>
<p class="marks"><span class="k">Missing:</span>{miss_html}</p>
""",
        unsafe_allow_html=True,
    )

    feedback = (result.get("ai_feedback") or "").strip()
    if feedback and "unavailable" not in feedback.lower():
        with st.expander("Recruiter notes on this job", expanded=True):
            st.markdown(feedback)
    elif feedback:
        st.caption("Written feedback isn't available right now. The score and skills above still apply.")


def render_review(review):
    if not isinstance(review, dict) or not review:
        st.caption("No feedback came back for this resume. Try again.")
        return
    score = review.get("score")
    if score is not None:
        st.markdown(f'<div class="review-score">{esc(score)}<small> / 100 overall</small></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**What's holding it back**")
        for item in review.get("criticisms") or []:
            st.markdown(f"- {item}")
    with c2:
        st.markdown("**What to change**")
        for item in review.get("suggestions") or []:
            st.markdown(f"- {item}")


# --- Main app ---
def run_search():
    q = st.session_state.query
    payload = {
        "title": q["title"],
        "location": q["location"],
        "page": st.session_state.page,
        "employment_type": None if q["employment"] == "Any" else q["employment"],
        "remote_type": None if q["remote"] == "Any" else q["remote"],
    }
    with st.spinner("Searching job listings…"):
        data, err = api("POST", "/search-jobs", json=payload, timeout=60.0)
    if err:
        st.error(err)
    else:
        st.session_state.jobs = data
        st.session_state.matches = {}


def resume_file():
    up = st.session_state.get("resume_upload")
    if not up:
        return None
    return {"file": (up.name, up.getvalue(), "application/pdf")}


def find_jobs_tab():
    # Resume, added once and used for every job
    with st.container(key="resume"):
        c_up, c_btn = st.columns([3, 1], vertical_alignment="center", gap="medium")
        with c_up:
            st.file_uploader(
                "Your resume (PDF)", type=["pdf"], key="resume_upload",
                help="Used for every job you check. It isn't stored after you sign out.",
            )
        with c_btn:
            review_clicked = st.button(
                "Get resume feedback", use_container_width=True,
                disabled=st.session_state.get("resume_upload") is None,
                help="General feedback on the resume itself, not tied to a job.",
            )
    if review_clicked:
        with st.spinner("Reading your resume…"):
            data, err = api("POST", "/review-resume", files=resume_file(), timeout=180.0)
        if err:
            st.error(err)
        else:
            st.session_state.review = data
    if st.session_state.review is not None:
        with st.expander("Feedback on your resume", expanded=True):
            render_review(st.session_state.review)

    st.write("")

    # Search
    with st.container(key="search"):
        with st.form("search_form", border=False):
            c1, c2, c3, c4, c5 = st.columns([3, 2.2, 1.5, 1.5, 1.1], vertical_alignment="bottom")
            title = c1.text_input("Job title", value="Python Developer")
            location = c2.text_input("Location", placeholder="City or country")
            employment = c3.selectbox("Type", ["Any", "Full-time", "Part-time", "Contract", "Internship"])
            remote = c4.selectbox("Work style", ["Any", "Remote", "Hybrid", "On-site"])
            go = c5.form_submit_button("Search", type="primary", use_container_width=True)
    if go:
        if not title.strip():
            st.error("Enter a job title to search for.")
        else:
            st.session_state.query = {"title": title.strip(), "location": location.strip(),
                                      "employment": employment, "remote": remote}
            st.session_state.page = 0
            run_search()

    jobs = st.session_state.jobs
    if jobs is None:
        st.caption("Search for a role to see live listings. Add your resume above to check how well it fits each one.")
        return
    if not jobs:
        st.info("No listings matched. Try a broader title or leave the location empty.")
        return

    has_resume = st.session_state.get("resume_upload") is not None
    st.write("")
    for i, job in enumerate(jobs):
        job_id = str(job.get("id") or i)
        title_text = job.get("title") or "Untitled role"
        company = job.get("company") or "Unknown company"
        desc = (job.get("description") or "").strip()
        preview = desc[:280] + ("…" if len(desc) > 280 else "")

        st.markdown(
            f"""
<div class="job">
  <h3>{esc(title_text)}</h3>
  <p class="where">{esc(company)}, {esc(job.get("location") or "Location not listed")}</p>
  <p class="desc">{esc(preview) or "This listing has no description."}</p>
</div>
""",
            unsafe_allow_html=True,
        )

        c_btn, c_more = st.columns([1, 3], vertical_alignment="center")
        with c_btn:
            check = st.button(
                "Check my fit", key=f"check_{i}", type="primary", use_container_width=True,
                disabled=not has_resume or not desc,
                help=None if has_resume else "Add your resume above first.",
            )
        if len(desc) > 280:
            with c_more:
                with st.popover("Full description"):
                    st.text(desc)

        if check:
            with st.spinner("Checking your resume against this job…"):
                data, err = api(
                    "POST", "/match-resume", timeout=90.0, files=resume_file(),
                    data={"job_description": desc, "job_skills": ",".join(job.get("skills") or []),
                          "job_title": title_text, "company": company},
                )
            if err:
                st.error(err)
            else:
                st.session_state.matches[job_id] = data
                st.session_state.history = None  # new entry; reload on next view

        if job_id in st.session_state.matches:
            render_match(st.session_state.matches[job_id])

        st.write("")

    # Pagination
    p_prev, p_label, p_next = st.columns([1, 2, 1], vertical_alignment="center")
    with p_prev:
        if st.button("Previous page", disabled=st.session_state.page == 0, use_container_width=True):
            st.session_state.page -= 1
            run_search()
            st.rerun()
    p_label.markdown(f"<p style='text-align:center;color:var(--ink-muted);margin:0'>Page {st.session_state.page + 1}</p>",
                     unsafe_allow_html=True)
    with p_next:
        if st.button("Next page", disabled=len(jobs) < PAGE_SIZE, use_container_width=True):
            st.session_state.page += 1
            run_search()
            st.rerun()


def history_tab():
    c1, c2 = st.columns([4, 1], vertical_alignment="center")
    c1.markdown("Every resume check you've run, newest first.")
    if c2.button("Refresh", use_container_width=True) or st.session_state.history is None:
        data, err = api("GET", "/history")
        if err:
            st.error(err)
            return
        st.session_state.history = data

    rows = st.session_state.history or []
    if not rows:
        st.info("No checks yet. Search for a job, add your resume, and choose Check my fit.")
        return

    df = pd.DataFrame(rows)
    # The backend stores naive UTC times; show them in Indian Standard Time.
    df["match_date"] = pd.to_datetime(df["match_date"]).dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata")
    st.dataframe(
        df[["job_title", "company", "match_score", "match_date"]],
        hide_index=True,
        use_container_width=True,
        column_config={
            "job_title": st.column_config.TextColumn("Job"),
            "company": st.column_config.TextColumn("Company"),
            "match_score": st.column_config.ProgressColumn("Match", format="%.0f%%", min_value=0, max_value=100),
            "match_date": st.column_config.DatetimeColumn("Checked", format="D MMM YYYY, h:mm a"),
        },
    )


def app():
    c1, c2, c3 = st.columns([4, 3, 1], vertical_alignment="center")
    c1.markdown('<p class="topbar-brand">JobFit</p>', unsafe_allow_html=True)
    c2.markdown(f'<p class="topbar-user">{esc(st.session_state.user_email)}</p>', unsafe_allow_html=True)
    if c3.button("Sign out", type="tertiary", use_container_width=True):
        sign_out()

    jobs_tab, hist_tab = st.tabs(["Find jobs", "History"])
    with jobs_tab:
        find_jobs_tab()
    with hist_tab:
        history_tab()


if st.session_state.token:
    app()
else:
    landing()
