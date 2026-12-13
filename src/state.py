"""Typed LangGraph state schema for the Talent Market Scout Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Complete state passed across LangGraph nodes and conditional edges.

    Every field has an explicit owner and purpose:
    - Input & Preferences: raw_request, user_id, preferred_currency, require_plan_confirmation
    - HITL Clarification: is_clear, clarifying_questions, clarification_answers, clarification_done, parsed_request
    - Search & Retrieval Loop: search_plan, plan_confirmed, messages, retry_count,
      broadening_history, raw_postings, deduped_postings, api_warnings, assumptions
    - Map-Reduce Analysis: batch_extractions, aggregated_metrics
    - Output & Grounding Verification: market_brief_json, market_brief_md,
      brief_retry_count, verification_errors
    """

    # Input & Preferences (Memory Store integration)
    raw_request: str
    user_id: str
    preferred_currency: str | None
    require_plan_confirmation: bool

    # Clarification (HITL Step 2)
    is_clear: bool
    clarifying_questions: list[str]
    clarification_answers: str | None
    clarification_done: bool
    parsed_request: dict[str, Any]

    # Search & Retrieval Loop (Step 3 + Optional Plan Confirmation)
    search_plan: dict[str, Any]
    plan_confirmed: bool
    messages: Annotated[list[BaseMessage], add_messages]
    retry_count: int
    broadening_history: list[str]
    raw_postings: Annotated[list[dict[str, Any]], operator.add]
    deduped_postings: list[dict[str, Any]]
    api_warnings: Annotated[list[str], operator.add]
    assumptions: Annotated[list[str], operator.add]

    # Map-Reduce Batch Analysis (Step 4)
    batch_extractions: Annotated[list[dict[str, Any]], operator.add]
    aggregated_metrics: dict[str, Any]

    # Final Outputs & Deterministic Grounding Guardrail (Step 5)
    market_brief_json: dict[str, Any]
    market_brief_md: str
    brief_retry_count: int
    verification_errors: list[str]


def build_initial_state(
    raw_request: str,
    user_id: str = "default_user",
    preferred_currency: str | None = None,
    require_plan_confirmation: bool = False,
) -> AgentState:
    """Create a clean, fully initialized AgentState dictionary for a new graph thread."""
    return {
        "raw_request": raw_request,
        "user_id": user_id,
        "preferred_currency": preferred_currency,
        "require_plan_confirmation": require_plan_confirmation,
        "is_clear": False,
        "clarifying_questions": [],
        "clarification_answers": None,
        "clarification_done": False,
        "parsed_request": {},
        "search_plan": {},
        "plan_confirmed": False,
        "messages": [],
        "retry_count": 0,
        "broadening_history": [],
        "raw_postings": [],
        "deduped_postings": [],
        "api_warnings": [],
        "assumptions": [],
        "batch_extractions": [],
        "aggregated_metrics": {},
        "market_brief_json": {},
        "market_brief_md": "",
        "brief_retry_count": 0,
        "verification_errors": [],
    }
