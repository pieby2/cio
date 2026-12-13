"""Tool-calling fetch agent and deterministic posting deduplication nodes."""

from __future__ import annotations

import math
import re
from typing import Any
from urllib.parse import urlsplit
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from src import config
from src.llm import get_fast_llm
from src.state import AgentState
from src.tools.adzuna import search_jobs
from src.tools.fallback_jobs import search_remote_jobs

FETCH_SYSTEM_PROMPT = """You are a job data retrieval agent. You have access to:
1. `search_jobs` (PRIMARY — Adzuna Jobs API). Always call `search_jobs` first for standard searches.
2. `search_remote_jobs` (SECONDARY FALLBACK — Remotive zero-key remote API). Call `search_remote_jobs` ONLY if:
   - `search_jobs` fails with a rate-limit / quota / credential error, OR
   - `country_code` is `'unsupported'` and the role is remote, OR
   - it is retry #2 (`attempt #3`) for a remote role and `search_jobs` returned 0 postings.

Execute the provided SearchPlan:
- Use `country_code`, `where`, and `max_days_old` from the plan.
- Call `search_jobs` for the `title_variants` in the plan (up to 2-3 parallel tool calls in one turn).
- Distribute `max_pages` (1 to 5, 50 results per page) so total fetched postings approach `target_postings`.
- Once tool results return, summarize briefly and stop calling tools unless a fallback is genuinely warranted.
"""


def _trailing_attempt_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Return messages from the most recent HumanMessage onward for the active fetch attempt."""
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], HumanMessage):
            return messages[idx:]
    return messages


def fetch_agent(state: AgentState) -> dict[str, Any]:
    """Invoke the tool-bound LLM to decide how to call `search_jobs` (or fallback) for the current plan."""
    plan = state.get("search_plan") or {}
    parsed = state.get("parsed_request") or {}
    messages = list(state.get("messages") or [])
    llm_with_tools = get_fast_llm(temperature=0.0).bind_tools([search_jobs, search_remote_jobs])

    # If the last message is a ToolMessage, ToolNode just ran; check step cap
    if messages and isinstance(messages[-1], ToolMessage):
        attempt_msgs = _trailing_attempt_messages(messages)
        tool_call_turns = sum(
            1 for m in attempt_msgs if isinstance(m, AIMessage) and getattr(m, "tool_calls", None)
        )
        if tool_call_turns >= config.MAX_AGENT_TOOL_STEPS:
            return {
                "messages": [
                    AIMessage(content="Reached maximum tool steps for this search pass; proceeding to deduplication.")
                ]
            }
        response = llm_with_tools.invoke([SystemMessage(content=FETCH_SYSTEM_PROMPT), *attempt_msgs])
        return {"messages": [response]}

    # Fresh fetch pass (from plan_search, confirm_plan, or broaden_search)
    retry_count = state.get("retry_count", 0)
    target = int(plan.get("target_postings") or 100)
    variants = plan.get("title_variants") or [parsed.get("role", "")]
    suggested_pages = max(1, min(config.MAX_FETCH_PAGES, math.ceil(target / (50 * max(1, len(variants))))))

    human_msg = HumanMessage(
        content=(
            f"Execute SearchPlan (attempt #{retry_count + 1}):\n"
            f"- country_code: {plan.get('country_code', '')}\n"
            f"- work_mode: {parsed.get('work_mode', 'unspecified')}\n"
            f"- title_variants: {variants}\n"
            f"- where: {plan.get('location', '')!r}\n"
            f"- max_days_old: {plan.get('max_days_old', 30)}\n"
            f"- target_postings: {target} (suggested max_pages per variant: {suggested_pages})\n"
            "Call `search_jobs` now (or `search_remote_jobs` only if fallback conditions apply)."
        )
    )
    response = llm_with_tools.invoke([SystemMessage(content=FETCH_SYSTEM_PROMPT), human_msg])
    return {"messages": [human_msg, response]}


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def _canonical_url(url: str) -> str:
    if not url:
        return ""
    parts = urlsplit(url.strip())
    return f"{parts.scheme}://{parts.netloc}{parts.path}".lower()


def dedupe_and_filter(state: AgentState) -> dict[str, Any]:
    """Deduplicate raw postings by Adzuna ID, URL, and normalized (company, title, location)."""
    raw = state.get("raw_postings") or []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_fingerprints: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, Any]] = []

    for posting in raw:
        pid = str(posting.get("id") or "").strip()
        url_key = _canonical_url(str(posting.get("redirect_url") or ""))
        fingerprint = (
            _normalize_text(str(posting.get("company") or "")),
            _normalize_text(str(posting.get("title") or "")),
            _normalize_text(str(posting.get("location") or "")),
        )

        if pid and pid in seen_ids:
            continue
        if url_key and url_key in seen_urls:
            continue
        if fingerprint != ("", "", "") and fingerprint in seen_fingerprints:
            continue

        if pid:
            seen_ids.add(pid)
        if url_key:
            seen_urls.add(url_key)
        seen_fingerprints.add(fingerprint)
        deduped.append(posting)

    # Cap at 250 postings to keep downstream batching bounded
    return {"deduped_postings": deduped[:250]}
