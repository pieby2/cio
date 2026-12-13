"""Minimal Streamlit UI for the Talent Market Scout Agent with HITL pause/resume & Store memory."""

from __future__ import annotations

import json
import os
import uuid
import streamlit as st

# Bridge Streamlit Community Cloud secrets into os.environ before importing src.*
try:
    for _key, _val in st.secrets.items():
        if isinstance(_val, str) and not os.environ.get(_key):
            os.environ[_key] = _val
except Exception:
    pass

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src import config
from src.graph import build_graph
from src.state import build_initial_state

st.set_page_config(
    page_title="Talent Market Scout Agent",
    page_icon="🧭",
    layout="wide",
)


@st.cache_resource
def get_runtime():
    """Persist checkpointer, InMemoryStore, and compiled graph across Streamlit reruns."""
    checkpointer = MemorySaver()
    store = InMemoryStore()
    graph = build_graph(checkpointer=checkpointer, store=store)
    return graph, store


graph, store = get_runtime()

st.title("Talent Market Scout Agent")
st.caption(
    "LangGraph HITL recruiting market analyst — gathers real job postings via Adzuna, "
    "analyzes batches in parallel via Send API, and computes traceable metrics in Python."
)

# Sidebar: User profile & Store memory + Confidence documentation
with st.sidebar:
    st.header("Session & Long-Term Memory")
    user_id = st.text_input("User ID (for LangGraph Store)", value="csm_demo_user")
    saved_prefs = store.get(("users", user_id), "preferences")
    saved_currency = saved_prefs.value.get("preferred_currency") if saved_prefs else None
    st.info(f"Saved Store currency for `{user_id}`: **{saved_currency or 'None yet'}**")

    currency_choice = st.selectbox(
        "Preferred Currency (optional)",
        options=["Auto (Store / Country Default)", "USD", "INR", "GBP", "EUR", "CAD", "AUD", "SGD"],
        index=0,
    )
    require_plan_confirm = st.checkbox(
        "Pause for Search Plan Confirmation (2nd HITL gate)",
        value=False,
    )

    st.divider()
    st.subheader("Confidence Thresholds")
    st.markdown(
        f"- **High**: ≥{config.HIGH_CONFIDENCE_MIN_POSTINGS} relevant postings "
        f"(≥{config.HIGH_CONFIDENCE_MIN_SALARIES} disclosed salaries), 0 retries\n"
        f"- **Medium**: {config.MEDIUM_CONFIDENCE_MIN_POSTINGS}–{config.HIGH_CONFIDENCE_MIN_POSTINGS - 1} postings "
        f"({config.MEDIUM_CONFIDENCE_MIN_SALARIES}–{config.HIGH_CONFIDENCE_MIN_SALARIES - 1} salaries) or 1 retry\n"
        f"- **Low**: <{config.MEDIUM_CONFIDENCE_MIN_POSTINGS} postings "
        f"(<{config.MEDIUM_CONFIDENCE_MIN_SALARIES} salaries) or 2 retries exhausted"
    )

# Initialize session state
if "thread_id" not in st.session_state:
    st.session_state.thread_id = None
if "graph_result" not in st.session_state:
    st.session_state.graph_result = None

# Request Input Form
with st.form("hiring_request_form"):
    raw_request = st.text_input(
        "Hiring Request",
        placeholder="e.g., 'Data Analyst, Bangalore' or 'Engineer, Texas'",
    )
    submitted = st.form_submit_button("Run Market Scout", type="primary")

if submitted and raw_request.strip():
    has_llm_key = bool(
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    if not has_llm_key:
        st.error(
            "Missing LLM API key (`GEMINI_API_KEY` / `GOOGLE_API_KEY` or `OPENAI_API_KEY`). "
            "Add it to `.env` locally or to **Manage app → Settings → Secrets** on Streamlit Community Cloud."
        )
        st.stop()
    thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.thread_id = thread_id
    preferred_curr = None if currency_choice.startswith("Auto") else currency_choice

    initial_state = build_initial_state(
        raw_request=raw_request.strip(),
        user_id=user_id.strip() or "csm_demo_user",
        preferred_currency=preferred_curr,
        require_plan_confirmation=require_plan_confirm,
    )
    with st.spinner("Running intake assessment & market analysis..."):
        st.session_state.graph_result = graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": thread_id}},
        )
    st.rerun()

result = st.session_state.graph_result
thread_id = st.session_state.thread_id

if result and thread_id:
    run_config = {"configurable": {"thread_id": thread_id}}

    # Case 1: Graph paused at an interrupt()
    if "__interrupt__" in result and result["__interrupt__"]:
        interrupt_obj = result["__interrupt__"][0]
        payload = getattr(interrupt_obj, "value", interrupt_obj)
        itype = payload.get("type", "clarification")

        if itype == "clarification":
            st.warning("Human-in-the-Loop Pause: Clarification Needed")
            if payload.get("reason"):
                st.write(f"**Why paused:** {payload['reason']}")
            for idx, q in enumerate(payload.get("questions") or [], start=1):
                st.markdown(f"**{idx}. {q}**")

            with st.form("clarify_form"):
                user_answer = st.text_area(
                    "Your Clarification",
                    placeholder="e.g., Software Engineer in Austin, Texas (Mid-level, USD)",
                )
                resume_btn = st.form_submit_button("Resume Graph with Answers", type="primary")

            if resume_btn:
                with st.spinner("Resuming thread and analyzing job market..."):
                    st.session_state.graph_result = graph.invoke(
                        Command(resume=user_answer),
                        config=run_config,
                    )
                st.rerun()

        elif itype == "plan_confirmation":
            st.warning("Human-in-the-Loop Pause: Confirm Search Plan")
            plan = payload.get("search_plan") or {}
            st.caption(f"Planner rationale: {plan.get('rationale', '')}")

            with st.form("confirm_plan_form"):
                col1, col2 = st.columns(2)
                with col1:
                    titles_str = st.text_input(
                        "Title Variants (comma-separated)",
                        value=", ".join(plan.get("title_variants") or []),
                    )
                    country_val = st.text_input("Country Code", value=plan.get("country_code", ""))
                with col2:
                    loc_val = st.text_input("Location (`where`)", value=plan.get("location", ""))
                    days_val = st.number_input(
                        "Max Days Old",
                        min_value=7,
                        max_value=120,
                        value=int(plan.get("max_days_old", 30)),
                    )
                approve_btn = st.form_submit_button("Approve & Fetch Postings", type="primary")

            if approve_btn:
                edited_plan = {
                    "title_variants": [t.strip() for t in titles_str.split(",") if t.strip()][:3],
                    "location": loc_val.strip(),
                    "country_code": country_val.strip().lower(),
                    "max_days_old": int(days_val),
                }
                with st.spinner("Fetching & analyzing job postings..."):
                    st.session_state.graph_result = graph.invoke(
                        Command(resume=edited_plan),
                        config=run_config,
                    )
                st.rerun()

    # Case 2: Completed run
    elif result.get("market_brief_json"):
        brief = result["market_brief_json"]
        metrics = result.get("aggregated_metrics") or {}
        counts = metrics.get("counts") or {}
        comp = metrics.get("compensation") or {}
        conf = metrics.get("confidence") or {}

        outlook = brief.get("hiring_outlook") or {}
        st.success(f"Outlook: **{outlook.get('rating', 'N/A')}** — {outlook.get('reason', '')}")

        m1, m2, m3, m4 = st.columns(4)
        emp_mix = metrics.get("employer_mix") or {}
        m1.metric(
            "Relevant Postings",
            counts.get("relevant", 0),
            f"{counts.get('deduped', 0)} unique · {emp_mix.get('agency_share_pct', 0.0)}% agency",
        )
        m2.metric("Pay Disclosure", f"{comp.get('disclosed_pct', 0.0)}%", f"{comp.get('disclosed_count', 0)} disclosed")
        m3.metric(
            f"Median Pay ({comp.get('currency', '')})",
            comp.get("formatted_median", "N/A"),
            "High dispersion" if comp.get("high_dispersion_warning") else None,
        )
        m4.metric("Demand Confidence", conf.get("demand", "Low"))

        tab_md, tab_data, tab_evidence, tab_json, tab_notes = st.tabs(
            [
                "Client Brief (Markdown)",
                "Skills & Employers",
                "Evidence & Audit Explorer",
                "Structured JSON",
                "Run Notes",
            ]
        )

        with tab_md:
            st.markdown(result.get("market_brief_md", ""))
            d1, d2 = st.columns(2)
            d1.download_button(
                "Download brief.md",
                data=result.get("market_brief_md", ""),
                file_name="brief.md",
                mime="text/markdown",
            )
            d2.download_button(
                "Download brief.json",
                data=json.dumps(brief, indent=2),
                file_name="brief.json",
                mime="application/json",
            )

        with tab_data:
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Top Requested Skills")
                st.dataframe(metrics.get("top_skills") or [], use_container_width=True)
            with c2:
                st.subheader("Top Hiring Employers")
                st.dataframe(metrics.get("top_employers") or [], use_container_width=True)
                st.caption(
                    f"Employer Mix: {emp_mix.get('direct_employer', 0)} direct · "
                    f"{emp_mix.get('staffing_agency', 0)} staffing agency · "
                    f"{emp_mix.get('unknown', 0)} unknown"
                )

        with tab_evidence:
            evidence = metrics.get("evidence_index") or {}
            st.subheader("Disclosed Salary Postings (Audit Trail)")
            disclosed_rows = evidence.get("disclosed_salaries") or []
            if disclosed_rows:
                st.dataframe(
                    disclosed_rows,
                    column_config={"redirect_url": st.column_config.LinkColumn("Posting URL")},
                    use_container_width=True,
                )
            else:
                st.info("No non-predicted disclosed salary postings in this sample.")

            outliers = evidence.get("excluded_outliers") or []
            if outliers:
                with st.expander(f"Excluded Salary Outliers ({len(outliers)})"):
                    st.dataframe(outliers, use_container_width=True)

            st.divider()
            e1, e2 = st.columns(2)
            with e1:
                st.subheader("Skill → Backing Postings")
                skill_examples = evidence.get("skill_examples") or {}
                if skill_examples:
                    sel_skill = st.selectbox("Inspect skill", list(skill_examples.keys()))
                    st.dataframe(
                        skill_examples.get(sel_skill) or [],
                        column_config={"redirect_url": st.column_config.LinkColumn("Posting URL")},
                        use_container_width=True,
                    )
            with e2:
                st.subheader("Employer → Backing Postings")
                emp_examples = evidence.get("top_employer_postings") or {}
                if emp_examples:
                    sel_emp = st.selectbox("Inspect employer", list(emp_examples.keys()))
                    st.dataframe(
                        emp_examples.get(sel_emp) or [],
                        column_config={"redirect_url": st.column_config.LinkColumn("Posting URL")},
                        use_container_width=True,
                    )

        with tab_json:
            st.json(brief)

        with tab_notes:
            st.json(brief.get("run_notes") or {})
            st.caption(f"Thread ID: `{thread_id}`")
