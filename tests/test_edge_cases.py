"""Comprehensive unit & graph integration tests for edge cases and HITL behavior."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
import httpx
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, Send
import pytest

from src import config
from src.graph import build_graph, route_after_dedupe
from src.nodes.analyzer import compute_aggregated_metrics
from src.nodes.fetcher import dedupe_and_filter
from src.nodes.writer import verify_market_brief
from src.schemas import (
    BatchExtractionResult,
    HiringOutlook,
    InsightItem,
    IntakeAssessment,
    MarketBrief,
    PostingExtraction,
    RecommendationBlock,
    RunNotes,
    SearchPlan,
    SkillAliasPair,
    SkillMergeMap,
)
from src.state import build_initial_state
from src.tools.adzuna import fetch_adzuna_pages
from src.tools.fallback_jobs import fetch_remotive_jobs


def _make_posting(
    pid: str,
    title: str = "Data Analyst",
    company: str = "Acme Corp",
    location: str = "Bangalore",
    salary_min: float | None = 1200000,
    salary_max: float | None = 1600000,
    predicted: str = "0",
    source_currency: str = "INR",
    days_ago: int = 3,
    description: str = "Looking for SQL, Python, and Power BI skills.",
) -> dict[str, Any]:
    created_dt = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return {
        "id": pid,
        "title": title,
        "company": company,
        "location": location,
        "area": [location],
        "created": created_dt.isoformat(),
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": predicted,
        "contract_time": "full_time",
        "contract_type": "permanent",
        "category": "IT Jobs",
        "redirect_url": f"https://www.adzuna.in/jobs/details/{pid}",
        "description": description,
        "country_code": "in",
        "source_currency": source_currency,
    }


def test_dedupe_id_url_and_fingerprint():
    postings = [
        _make_posting("1", title="Data Analyst", company="Flipkart", location="Bangalore"),
        _make_posting("1", title="Data Analyst", company="Flipkart", location="Bangalore"),  # dup ID
        {
            **_make_posting("2", title="Data Analyst", company="Flipkart", location="Bangalore"),
            "redirect_url": "https://www.adzuna.in/jobs/details/1?utm_source=x",  # dup URL path
        },
        _make_posting("3", title=" data analyst ", company="FLIPKART", location="bangalore"),  # dup fingerprint
        _make_posting("4", title="Senior Data Analyst", company="Swiggy", location="Bangalore"),
    ]
    out = dedupe_and_filter({"raw_postings": postings})
    assert [p["id"] for p in out["deduped_postings"]] == ["1", "4"]


def test_salary_normalization_and_predicted_filtering():
    postings = [
        # Predicted salary MUST be excluded from disclosed stats
        _make_posting("1", salary_min=100000, salary_max=120000, predicted="1", source_currency="USD"),
        # Hourly USD ($50/hr -> $104,000/yr)
        _make_posting(
            "2",
            salary_min=50,
            salary_max=50,
            predicted="0",
            source_currency="USD",
            description="Contract rate $50 per hour.",
        ),
        # Monthly USD ($6,000/mo -> $72,000/yr)
        _make_posting(
            "3",
            salary_min=6000,
            salary_max=6000,
            predicted="0",
            source_currency="USD",
            description="Paid $6,000 per month.",
        ),
        # Annual USD ($120,000 - $140,000 -> $130,000/yr)
        _make_posting(
            "4",
            salary_min=120000,
            salary_max=140000,
            predicted="0",
            source_currency="USD",
            description="Annual base salary.",
        ),
        # Outlier ($50M) should be excluded
        _make_posting("5", salary_min=50000000, salary_max=50000000, predicted="0", source_currency="USD"),
    ]
    extractions = [{"posting_id": str(i), "is_relevant": True, "skills": ["SQL"]} for i in range(1, 6)]
    metrics = compute_aggregated_metrics(
        deduped_postings=postings,
        batch_extractions=extractions,
        raw_postings_count=5,
        target_currency="USD",
        retry_count=0,
    )
    comp = metrics["compensation"]
    assert comp["sufficient_data"] is True
    assert comp["disclosed_count"] == 3
    assert comp["predicted_only_excluded"] == 1
    assert comp["disclosed_pct"] == 60.0
    assert comp["median"] == 104000.0
    assert comp["p25"] == 88000.0
    assert comp["p75"] == 117000.0


def test_insufficient_disclosed_salary_threshold():
    postings = [
        _make_posting("1", salary_min=100000, salary_max=120000, predicted="0", source_currency="USD"),
        _make_posting("2", salary_min=110000, salary_max=130000, predicted="1", source_currency="USD"),
        _make_posting("3", salary_min=None, salary_max=None, predicted="0", source_currency="USD"),
    ]
    extractions = [{"posting_id": str(i), "is_relevant": True, "skills": ["Python"]} for i in range(1, 4)]
    metrics = compute_aggregated_metrics(postings, extractions, 3, "USD", retry_count=0)
    assert metrics["compensation"]["sufficient_data"] is False
    assert metrics["compensation"]["disclosed_count"] == 1
    assert metrics["confidence"]["demand"] == "Low"
    assert metrics["confidence"]["compensation"] == "Low"


def test_skill_dedupe_per_posting_and_canonicalization():
    postings = [_make_posting("1"), _make_posting("2")]
    extractions = [
        {
            "posting_id": "1",
            "is_relevant": True,
            "skills": [
                config.canonicalize_skill("postgres"),
                config.canonicalize_skill("PostgreSQL"),
                config.canonicalize_skill("powerbi"),
            ],
        },
        {
            "posting_id": "2",
            "is_relevant": True,
            "skills": [config.canonicalize_skill("postgresql")],
        },
    ]
    # Simulate analyze_batch per-posting dedupe on extraction 1
    deduped_skills_1 = list(dict.fromkeys(extractions[0]["skills"]))
    extractions[0]["skills"] = deduped_skills_1

    metrics = compute_aggregated_metrics(postings, extractions, 2, "INR", retry_count=0)
    skill_map = {s["skill"]: s["posting_count"] for s in metrics["top_skills"]}
    assert skill_map["PostgreSQL"] == 2
    assert skill_map["Power BI"] == 1


def test_adzuna_rate_limit_retry_and_unsupported_country(monkeypatch):
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "test_id")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "test_key")

    # 1. Unsupported country
    postings, warnings, total = fetch_adzuna_pages("jp", "Data Analyst")
    assert postings == []
    assert total == 0
    assert any("not supported" in w for w in warnings)

    # 2. HTTP 429 once, then 200 OK via tenacity retry
    attempts = {"count": 0}

    def handler_429_then_ok(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, text="Rate limit")
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "999",
                        "title": "Data Analyst",
                        "company": {"display_name": "TestCo"},
                        "location": {"display_name": "Bangalore", "area": ["India", "Bangalore"]},
                        "created": "2026-12-01T00:00:00Z",
                        "salary_min": 900000,
                        "salary_max": 1200000,
                        "salary_is_predicted": "0",
                        "redirect_url": "https://adzuna.in/999",
                        "description": "SQL and Python",
                    }
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler_429_then_ok))
    postings, warnings, total = fetch_adzuna_pages("in", "Data Analyst", where="Bangalore", client=client)
    assert attempts["count"] == 2
    assert len(postings) == 1
    assert warnings == []
    assert total == 1

    # 3. Persistent 429 returns structured warning without raising
    def handler_always_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Too many requests")

    client_fail = httpx.Client(transport=httpx.MockTransport(handler_always_429))
    postings, warnings, total = fetch_adzuna_pages("in", "Data Analyst", client=client_fail)
    assert postings == []
    assert len(warnings) == 1
    assert "rate limit" in warnings[0].lower() or "429" in warnings[0]


def test_route_after_dedupe_send_fanout_for_250_postings():
    postings = [_make_posting(str(i)) for i in range(250)]
    state = {
        "deduped_postings": postings,
        "retry_count": 0,
        "search_plan": {"country_code": "in"},
        "parsed_request": {"role": "Data Analyst", "location": "Bangalore", "work_mode": "unspecified"},
    }
    routes = route_after_dedupe(state)  # type: ignore[arg-type]
    assert isinstance(routes, list)
    assert len(routes) == 10
    assert all(isinstance(r, Send) and r.node == "analyze_batch" for r in routes)
    assert sum(len(r.arg["postings"]) for r in routes) == 250


class _FakeToolBoundLLM:
    """Mock tool-bound LLM for fetch_agent that invokes search_jobs once per fetch round."""

    def invoke(self, messages):
        last = messages[-1]
        if last.type == "tool":
            return AIMessage(content="Fetched batch complete.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "name": "search_jobs",
                    "args": {
                        "what": "Software Engineer",
                        "country_code": "us",
                        "where": "Texas",
                        "max_days_old": 30,
                        "max_pages": 2,
                    },
                }
            ],
        )


def _patch_llm_and_fetch(monkeypatch, postings_per_call: list[dict[str, Any]], clear_intake: bool):
    """Monkeypatch LLM structured calls and Adzuna HTTP fetch for deterministic graph tests."""
    import src.nodes.intake as intake_mod
    import src.nodes.planner as planner_mod
    import src.nodes.fetcher as fetcher_mod
    import src.nodes.analyzer as analyzer_mod
    import src.nodes.writer as writer_mod
    import src.tools.adzuna as adzuna_mod

    def fake_structured(schema_cls, messages, primary_llm=None, fallback_llm=None):
        if schema_cls is IntakeAssessment:
            if clear_intake:
                return IntakeAssessment(
                    is_clear=True,
                    clarity_reason="Role and city are specific.",
                    clarifying_questions=[],
                    role="Data Analyst",
                    location="Bangalore",
                    country_code="in",
                    seniority=None,
                    work_mode="unspecified",
                    currency=None,
                )
            return IntakeAssessment(
                is_clear=False,
                clarity_reason="Both 'Engineer' and 'Texas' are too broad.",
                clarifying_questions=[
                    "Which engineering discipline (Software, Mechanical, Civil)?",
                    "Do you want a specific Texas city (e.g., Austin, Dallas) or statewide?",
                ],
                role="Engineer",
                location="Texas",
                country_code="us",
                seniority=None,
                work_mode="unspecified",
                currency=None,
            )

        if schema_cls is SearchPlan:
            return SearchPlan(
                country_code="us" if not clear_intake else "in",
                title_variants=["Software Engineer"] if not clear_intake else ["Data Analyst"],
                location="Texas" if not clear_intake else "Bangalore",
                max_days_old=30,
                target_postings=100,
                rationale="Targeted query plan.",
            )

        if schema_cls is BatchExtractionResult:
            # Parse posting IDs from prompt
            content = messages[-1].content
            ids = [
                line.split("id:", 1)[1].strip()
                for line in content.splitlines()
                if line.startswith("id:")
            ]
            return BatchExtractionResult(
                extractions=[
                    PostingExtraction(
                        posting_id=pid,
                        is_relevant=True,
                        relevance_reason="Matches target role.",
                        skills=["Python", "SQL", "PostgreSQL"],
                    )
                    for pid in ids
                ]
            )

        if schema_cls is SkillMergeMap:
            return SkillMergeMap(mappings=[])

        if schema_cls is MarketBrief:
            return MarketBrief(
                role="Software Engineer",
                location="Texas",
                country_code="us",
                currency="USD",
                summary="Market summary grounded in fetched postings.",
                insights=[
                    InsightItem(
                        category="Demand & Volume",
                        finding="Observed postings analyzed deterministically.",
                        confidence="Low",
                        evidence_count=len(postings_per_call),
                    ),
                    InsightItem(
                        category="Compensation",
                        finding="Compensation metrics computed from disclosed salaries.",
                        confidence="Low",
                        evidence_count=0,
                    ),
                    InsightItem(
                        category="Skills",
                        finding="Top skills include Python, SQL, and PostgreSQL.",
                        confidence="Low",
                        evidence_count=len(postings_per_call),
                    ),
                ],
                recommendations=RecommendationBlock(
                    suggested_title="Software Engineer",
                    salary_band="Insufficient disclosed salary data",
                    top_skills=["Python", "SQL", "PostgreSQL"],
                    ad_strategy_note="Specify city and salary band to lift conversion.",
                ),
                hiring_outlook=HiringOutlook(
                    rating="Competitive",
                    reason="Multiple employers competing for core engineering skills.",
                ),
                run_notes=RunNotes(
                    questions_asked=[],
                    answers_given=[],
                    postings_fetched=0,
                    postings_deduped=0,
                    postings_relevant=0,
                    broadening_steps=[],
                    assumptions=[],
                    currency_and_salary_notes="",
                    api_warnings=[],
                ),
            )
        raise ValueError(f"Unexpected schema {schema_cls}")

    class _FakeLLMWrapper:
        def bind_tools(self, tools):
            return _FakeToolBoundLLM()

    monkeypatch.setattr(intake_mod, "invoke_structured_with_fallback", fake_structured)
    monkeypatch.setattr(planner_mod, "invoke_structured_with_fallback", fake_structured)
    monkeypatch.setattr(analyzer_mod, "invoke_structured_with_fallback", fake_structured)
    monkeypatch.setattr(writer_mod, "invoke_structured_with_fallback", fake_structured)
    monkeypatch.setattr(fetcher_mod, "get_fast_llm", lambda temperature=0.0: _FakeLLMWrapper())
    monkeypatch.setattr(
        adzuna_mod,
        "fetch_adzuna_pages",
        lambda **kwargs: (list(postings_per_call), [], len(postings_per_call)),
    )


def test_end_to_end_hitl_clarify_vague_answer_and_zero_postings_broadening(monkeypatch):
    """Tests ambiguous intake -> interrupt() -> vague resume -> 2 broadening retries -> 0 postings brief."""
    _patch_llm_and_fetch(monkeypatch, postings_per_call=[], clear_intake=False)
    store = InMemoryStore()
    graph = build_graph(checkpointer=MemorySaver(), store=store)
    cfg = {"configurable": {"thread_id": "test-hitl-zero"}}

    paused = graph.invoke(
        build_initial_state("Engineer, Texas", user_id="u1"),
        config=cfg,
    )
    assert "__interrupt__" in paused
    assert len(paused["__interrupt__"][0].value["questions"]) == 2

    # Resume with a vague answer ("any") — must NOT loop back to clarify_with_user!
    final = graph.invoke(Command(resume="any"), config=cfg)
    assert "__interrupt__" not in final
    assert final["clarification_done"] is True
    assert final["retry_count"] == 2  # Broadened at most twice
    assert len(final["broadening_history"]) == 2
    assert final["aggregated_metrics"]["counts"]["relevant"] == 0
    assert final["aggregated_metrics"]["confidence"]["demand"] == "Low"
    assert "any" in final["market_brief_json"]["run_notes"]["answers_given"]
    assert final["market_brief_json"]["run_notes"]["broadening_steps"] == final["broadening_history"]


def test_end_to_end_250_postings_confirm_plan_and_store_memory(monkeypatch):
    """Tests >200 postings batching via Send, 2nd HITL plan confirmation, and InMemoryStore currency memory."""
    large_postings = [_make_posting(f"p-{i}", company=f"Employer-{i}") for i in range(250)]
    _patch_llm_and_fetch(monkeypatch, postings_per_call=large_postings, clear_intake=True)

    store = InMemoryStore()
    # Pre-seed user preference in Store to test cross-run memory recall
    store.put(("users", "repeat_csm"), "preferences", {"preferred_currency": "GBP"})
    graph = build_graph(checkpointer=MemorySaver(), store=store)

    cfg = {"configurable": {"thread_id": "test-250-confirm"}}
    paused = graph.invoke(
        build_initial_state(
            "Data Analyst, Bangalore",
            user_id="repeat_csm",
            require_plan_confirmation=True,
        ),
        config=cfg,
    )
    assert "__interrupt__" in paused
    assert paused["__interrupt__"][0].value["type"] == "plan_confirmation"

    final = graph.invoke(
        Command(resume={"title_variants": ["Data Analyst", "BI Analyst"], "max_days_old": 45}),
        config=cfg,
    )
    assert final["plan_confirmed"] is True
    assert final["search_plan"]["title_variants"] == ["Data Analyst", "BI Analyst"]
    assert final["aggregated_metrics"]["counts"]["relevant"] == 250
    assert final["aggregated_metrics"]["confidence"]["demand"] == "High"
    assert final["market_brief_json"]["currency"] == "GBP"
    assert "Applied saved user preference currency 'GBP'" in " ".join(
        final["market_brief_json"]["run_notes"]["assumptions"]
    )
    # verify_brief should have repaired mocked "Low" confidence to "High" for 250 postings
    assert final["brief_retry_count"] == 1
    assert final["market_brief_json"]["insights"][0]["confidence"] == "High"


def test_agency_mix_dispersion_warning_and_evidence_lineage():
    postings = [
        _make_posting("1", company="Randstad Staffing", salary_min=1000000, salary_max=1200000, predicted="0"),
        _make_posting("2", company="Acme Product Co", salary_min=1200000, salary_max=1400000, predicted="0"),
        _make_posting("3", company="Beta Tech", salary_min=9500000, salary_max=10500000, predicted="0"),
    ]
    extractions = [
        {"posting_id": "1", "is_relevant": True, "employer_type": "unknown", "skills": ["Data Analysis", "Data Analytics"]},
        {"posting_id": "2", "is_relevant": True, "employer_type": "direct_employer", "skills": ["SQL"]},
        {"posting_id": "3", "is_relevant": True, "employer_type": "direct_employer", "skills": ["Data Analytics"]},
    ]
    metrics = compute_aggregated_metrics(
        postings,
        extractions,
        3,
        "INR",
        retry_count=0,
        skill_alias_map={"Data Analytics": "Data Analysis"},
    )
    assert metrics["employer_mix"]["staffing_agency"] == 1
    assert metrics["employer_mix"]["direct_employer"] == 2
    assert metrics["employer_mix"]["agency_share_pct"] == 33.3
    # Merging Data Analytics -> Data Analysis on posting 1 must count once for posting 1 + once for posting 3 = 2
    skill_counts = {s["skill"]: s["posting_count"] for s in metrics["top_skills"]}
    assert skill_counts["Data Analysis"] == 2
    assert metrics["compensation"]["high_dispersion_warning"] is True
    assert len(metrics["evidence_index"]["disclosed_salaries"]) == 3
    assert "Data Analysis" in metrics["evidence_index"]["skill_examples"]


def test_verify_market_brief_detects_hallucinations():
    metrics = {
        "counts": {"raw_fetched": 10, "deduped": 10, "relevant": 5},
        "compensation": {"sufficient_data": False, "disclosed_count": 1},
        "top_skills": [{"skill": "SQL", "posting_count": 4, "share_pct": 80.0}],
        "confidence": {"demand": "Low", "compensation": "Low", "skills": "Low"},
    }
    bad_brief = {
        "insights": [
            {"category": "Demand & Volume", "confidence": "High", "evidence_count": 99, "finding": "..."},
            {"category": "Compensation", "confidence": "Medium", "evidence_count": 5, "finding": "..."},
        ],
        "recommendations": {
            "salary_band": "$140,000 - $180,000",
            "top_skills": ["SQL", "Rust"],  # Rust not in metrics!
        },
    }
    errors = verify_market_brief(bad_brief, metrics)
    assert any("Rust" in e for e in errors)
    assert any("insufficient" in e.lower() for e in errors)
    assert any("High" in e for e in errors)
    assert any("exceeds relevant" in e for e in errors)


def test_remotive_fallback_parses_jobs():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": 42,
                        "title": "Remote Data Analyst",
                        "company_name": "RemoteCo",
                        "candidate_required_location": "USA",
                        "publication_date": "2026-12-10T00:00:00",
                        "job_type": "full_time",
                        "category": "Data",
                        "url": "https://remotive.com/remote-jobs/42",
                        "description": "<p>Needs SQL and Python</p>",
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    postings, warnings = fetch_remotive_jobs("Data Analyst", client=client)
    assert len(postings) == 1
    assert postings[0]["id"] == "remotive-42"
    assert postings[0]["description"] == "Needs SQL and Python"
    assert any("Remotive fallback" in w for w in warnings)
