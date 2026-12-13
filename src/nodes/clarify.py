"""Dedicated Human-in-the-Loop (HITL) clarification node using LangGraph interrupt().

CRITICAL LANGGRAPH RULE:
This node intentionally contains ZERO LLM calls before or after interrupt().
When a graph resumes with Command(resume=...), LangGraph re-executes the interrupted
node from its first line. Keeping this node pure prevents duplicate LLM calls and side effects.
"""

from __future__ import annotations

from typing import Any
from langgraph.types import interrupt

from src.state import AgentState

_VAGUE_ANSWERS = {
    "",
    "any",
    "anything",
    "whatever",
    "not sure",
    "unsure",
    "idk",
    "don't know",
    "dont know",
    "no preference",
    "all",
    "skip",
    "n/a",
    "na",
}


def clarify_with_user(state: AgentState) -> dict[str, Any]:
    """Pause execution via interrupt() to collect user answers to clarifying questions."""
    questions = state.get("clarifying_questions") or []
    reason = (state.get("parsed_request") or {}).get(
        "clarity_reason",
        "Additional detail is needed to narrow the role and location.",
    )

    user_response = interrupt(
        {
            "type": "clarification",
            "questions": questions,
            "reason": reason,
            "parsed_request": state.get("parsed_request", {}),
        }
    )

    answer_text = str(user_response or "").strip()
    assumptions: list[str] = []

    if answer_text.lower() in _VAGUE_ANSWERS:
        assumptions.append(
            f"User provided a non-specific clarification reply ({answer_text or 'empty'}); "
            "proceeded with broad role/location defaults without looping again."
        )
        if not answer_text:
            answer_text = "(No specifics provided — proceed with defaults)"

    return {
        "clarification_answers": answer_text,
        "clarification_done": True,
        "assumptions": assumptions,
    }
