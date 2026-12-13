"""LangGraph StateGraph wiring, conditional routing, Send fan-out, checkpointer, and Store."""

from __future__ import annotations

from typing import Any
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send

from src import config
from src.nodes.analyzer import aggregate_metrics, analyze_batch
from src.nodes.clarify import clarify_with_user
from src.nodes.fetcher import dedupe_and_filter, fetch_agent
from src.nodes.intake import intake_and_assess
from src.nodes.planner import broaden_search, confirm_plan, plan_search
from src.nodes.writer import verify_brief, write_brief
from src.state import AgentState
from src.tools.adzuna import search_jobs
from src.tools.fallback_jobs import search_remote_jobs


def route_after_intake(state: AgentState) -> str:
    """Conditional edge: route to HITL clarification if ambiguous, else directly to planning."""
    if (
        not state.get("is_clear", False)
        and not state.get("clarification_done", False)
        and bool(state.get("clarifying_questions"))
    ):
        return "clarify_with_user"
    return "plan_search"


def route_after_plan(state: AgentState) -> str:
    """Conditional edge: optional second HITL pause to approve/edit search plan."""
    if state.get("require_plan_confirmation", False) and not state.get("plan_confirmed", False):
        return "confirm_plan"
    return "fetch_agent"


def route_after_fetch_agent(state: AgentState) -> str:
    """Conditional edge: execute pending tool calls or advance to deduplication."""
    messages = state.get("messages") or []
    if messages and getattr(messages[-1], "tool_calls", None):
        return "tools"
    return "dedupe_and_filter"


def route_after_dedupe(state: AgentState) -> str | list[Send]:
    """Conditional edge: broaden search (max 2 retries) or fan out batches via Send API."""
    deduped = state.get("deduped_postings") or []
    retry_count = int(state.get("retry_count", 0))
    plan = state.get("search_plan") or {}
    country_code = str(plan.get("country_code") or "").strip().lower()

    if (
        country_code in config.SUPPORTED_ADZUNA_COUNTRIES
        and len(deduped) < config.MIN_POSTINGS_THRESHOLD
        and retry_count < config.MAX_BROADEN_RETRIES
    ):
        return "broaden_search"

    if not deduped:
        return "aggregate_metrics"

    parsed = state.get("parsed_request") or {}
    batch_size = max(1, config.BATCH_SIZE)
    sends: list[Send] = []
    for idx in range(0, len(deduped), batch_size):
        chunk = deduped[idx : idx + batch_size]
        sends.append(
            Send(
                "analyze_batch",
                {
                    "batch_id": idx // batch_size,
                    "postings": chunk,
                    "role": parsed.get("role", ""),
                    "location": parsed.get("location", ""),
                    "seniority": parsed.get("seniority"),
                    "work_mode": parsed.get("work_mode", "unspecified"),
                },
            )
        )
    return sends


def route_after_verify(state: AgentState) -> str:
    """Conditional edge: retry write_brief once if verification_errors remain, else END."""
    if state.get("verification_errors"):
        return "write_brief"
    return END


def build_graph(
    checkpointer: Any | None = None,
    store: Any | None = None,
):
    """Compile and return the Talent Market Scout StateGraph."""
    builder = StateGraph(AgentState)

    # Nodes
    builder.add_node("intake_and_assess", intake_and_assess)
    builder.add_node("clarify_with_user", clarify_with_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("confirm_plan", confirm_plan)
    builder.add_node("fetch_agent", fetch_agent)
    builder.add_node("tools", ToolNode([search_jobs, search_remote_jobs]))
    builder.add_node("dedupe_and_filter", dedupe_and_filter)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyze_batch", analyze_batch)
    builder.add_node("aggregate_metrics", aggregate_metrics)
    builder.add_node("write_brief", write_brief)
    builder.add_node("verify_brief", verify_brief)

    # Edges
    builder.add_edge(START, "intake_and_assess")
    builder.add_conditional_edges(
        "intake_and_assess",
        route_after_intake,
        {"clarify_with_user": "clarify_with_user", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify_with_user", "plan_search")
    builder.add_conditional_edges(
        "plan_search",
        route_after_plan,
        {"confirm_plan": "confirm_plan", "fetch_agent": "fetch_agent"},
    )
    builder.add_edge("confirm_plan", "fetch_agent")
    builder.add_conditional_edges(
        "fetch_agent",
        route_after_fetch_agent,
        {"tools": "tools", "dedupe_and_filter": "dedupe_and_filter"},
    )
    builder.add_edge("tools", "fetch_agent")
    builder.add_conditional_edges(
        "dedupe_and_filter",
        route_after_dedupe,
        ["broaden_search", "aggregate_metrics", "analyze_batch"],
    )
    builder.add_edge("broaden_search", "fetch_agent")
    builder.add_edge("analyze_batch", "aggregate_metrics")
    builder.add_edge("aggregate_metrics", "write_brief")
    builder.add_edge("write_brief", "verify_brief")
    builder.add_conditional_edges(
        "verify_brief",
        route_after_verify,
        {"write_brief": "write_brief", END: END},
    )

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    active_store = store if store is not None else InMemoryStore()
    return builder.compile(checkpointer=active_checkpointer, store=active_store)


# Shared default runtime instances for CLI / single-process usage
default_checkpointer = MemorySaver()
default_store = InMemoryStore()
scout_graph = build_graph(checkpointer=default_checkpointer, store=default_store)
