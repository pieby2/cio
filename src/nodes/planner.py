"""Search planning, optional plan-confirmation HITL gate, and broadening retry logic."""

from __future__ import annotations

import re
from typing import Any
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from src import config
from src.llm import invoke_structured_with_fallback
from src.schemas import SearchPlan
from src.state import AgentState

PLANNER_SYSTEM_PROMPT = """You are designing an Adzuna Jobs API search plan for a recruiting market brief.
Given the parsed hiring request and any user clarification answers:
1. Determine the exact 2-letter Adzuna country_code (e.g., 'in', 'us', 'gb', 'ca', 'au', 'de', 'sg', or 'unsupported').
2. Produce 1 to 3 concise, high-signal job title_variants (e.g., for 'Data Analyst': ['Data Analyst', 'Business Data Analyst']).
   - Avoid Boolean operators or quotes; Adzuna matches keywords cleanly.
   - If the user answered vaguely (e.g., 'any'), pick the most common representative role (e.g., 'Software Engineer' for generic 'Engineer') and target the major metro or statewide scope.
3. Set 'location' for Adzuna's `where` parameter:
   - Use city or 'City, State' when specified (e.g., 'Bangalore', 'Austin, Texas', 'London').
   - Use state/region name if statewide (e.g., 'Texas').
   - Use '' (empty string) for nationwide or fully remote-in-country searches.
4. Set max_days_old (default 30) and target_postings (default 100, up to 250).
"""

_SENIORITY_RE = re.compile(
    r"\b(senior|sr\.?|staff|principal|lead|junior|jr\.?|entry[- ]level|associate|mid[- ]level|i+|ii|iii|iv)\b",
    flags=re.IGNORECASE,
)


def plan_search(state: AgentState, *, store: BaseStore) -> dict[str, Any]:
    """Generate a structured SearchPlan incorporating any clarification answers."""
    parsed = dict(state.get("parsed_request") or {})
    clarification = state.get("clarification_answers")
    raw_request = state["raw_request"]

    prompt_parts = [
        f"Original request: {raw_request}",
        f"Initial parsed fields: {parsed}",
    ]
    if clarification:
        prompt_parts.append(f"User clarification answers: {clarification}")
        prompt_parts.append(
            "Incorporate the user's clarification into the title_variants, location, and country_code."
        )

    plan: SearchPlan = invoke_structured_with_fallback(
        SearchPlan,
        [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(content="\n".join(prompt_parts)),
        ],
    )

    country_code = (plan.country_code or parsed.get("country_code") or "").strip().lower()
    if country_code == "uk":
        country_code = "gb"

    # Update parsed_request if clarification refined the primary role/location
    if clarification and plan.title_variants:
        parsed["role"] = plan.title_variants[0]
    if clarification:
        parsed["location"] = plan.location or parsed.get("location", "")
    parsed["country_code"] = country_code

    # Check if clarification mentioned a currency override
    resolved_currency = state.get("preferred_currency") or parsed.get("currency")
    if clarification:
        for code in ("USD", "INR", "GBP", "EUR", "CAD", "AUD", "SGD"):
            if re.search(rf"\b{code}\b", clarification, re.IGNORECASE):
                resolved_currency = code
                if store is not None:
                    user_id = state.get("user_id") or "default_user"
                    store.put(("users", user_id), "preferences", {"preferred_currency": code})
                break

    if not resolved_currency:
        resolved_currency = config.COUNTRY_DEFAULT_CURRENCY.get(country_code, "USD")
    parsed["currency"] = resolved_currency

    assumptions: list[str] = []
    if clarification and any(
        token in clarification.lower()
        for token in ("any", "whatever", "not sure", "skip", "no preference")
    ):
        assumptions.append(
            f"Based on vague clarification, defaulted search to '{plan.title_variants[0]}' "
            f"in '{plan.location or country_code.upper()}'."
        )

    return {
        "parsed_request": parsed,
        "preferred_currency": resolved_currency,
        "search_plan": {
            "country_code": country_code,
            "title_variants": plan.title_variants,
            "location": plan.location.strip(),
            "max_days_old": plan.max_days_old,
            "target_postings": plan.target_postings,
            "rationale": plan.rationale,
        },
        "assumptions": assumptions,
    }


def confirm_plan(state: AgentState) -> dict[str, Any]:
    """Optional second HITL gate allowing the user to approve or edit the search plan.

    Contains zero LLM calls to remain safe across LangGraph interrupt/resume replays.
    """
    current_plan = dict(state.get("search_plan") or {})
    decision = interrupt(
        {
            "type": "plan_confirmation",
            "search_plan": current_plan,
            "message": "Review the search plan. Approve as-is or provide edited fields.",
        }
    )

    updated_plan = dict(current_plan)
    assumptions: list[str] = []

    if isinstance(decision, dict):
        if decision.get("title_variants"):
            updated_plan["title_variants"] = [
                str(t).strip() for t in decision["title_variants"] if str(t).strip()
            ][:3]
        if "location" in decision and decision["location"] is not None:
            updated_plan["location"] = str(decision["location"]).strip()
        if decision.get("max_days_old"):
            updated_plan["max_days_old"] = int(decision["max_days_old"])
        if decision.get("country_code"):
            updated_plan["country_code"] = str(decision["country_code"]).strip().lower()
        if updated_plan != current_plan:
            assumptions.append(
                f"User edited the search plan prior to fetching: {updated_plan}."
            )
    elif isinstance(decision, str) and decision.strip().lower() not in {"", "ok", "yes", "approve", "approved"}:
        # Treat plain text edit as a revised primary title/location hint if user typed text
        assumptions.append(f"User plan confirmation note: {decision.strip()}")

    return {
        "search_plan": updated_plan,
        "plan_confirmed": True,
        "assumptions": assumptions,
    }


def broaden_search(state: AgentState) -> dict[str, Any]:
    """Widen search parameters when retrieved postings fall below MIN_POSTINGS_THRESHOLD."""
    retry_num = state.get("retry_count", 0) + 1
    plan = dict(state.get("search_plan") or {})
    history = list(state.get("broadening_history") or [])

    variants = list(plan.get("title_variants") or [])
    old_days = int(plan.get("max_days_old") or 30)
    old_location = str(plan.get("location") or "")

    if retry_num == 1:
        # Retry 1: strip seniority qualifiers & widen recency window
        stripped_variants: list[str] = []
        for title in variants:
            cleaned = re.sub(r"\s+", " ", _SENIORITY_RE.sub("", title)).strip(" ,-/")
            if cleaned and cleaned not in stripped_variants:
                stripped_variants.append(cleaned)
            if title not in stripped_variants:
                stripped_variants.append(title)
        if not stripped_variants and variants:
            stripped_variants = variants
        new_variants = stripped_variants[:3]
        new_days = max(60, min(old_days * 2, 90))
        plan["title_variants"] = new_variants
        plan["max_days_old"] = new_days
        step_desc = (
            f"Retry 1: Widened title variants to {new_variants} (removed seniority qualifiers) "
            f"and extended lookback from {old_days}d to {new_days}d."
        )
    else:
        # Retry 2: broaden geography (city -> state/region or nationwide) + 90d window
        if "," in old_location:
            new_location = old_location.split(",", 1)[1].strip()
        elif old_location:
            new_location = ""
        else:
            new_location = ""
        new_days = max(90, old_days)
        plan["location"] = new_location
        plan["max_days_old"] = new_days
        loc_label = new_location or f"nationwide ({plan.get('country_code', '').upper()})"
        step_desc = (
            f"Retry 2: Expanded geography from '{old_location or 'countrywide'}' to '{loc_label}' "
            f"and extended lookback to {new_days}d."
        )

    history.append(step_desc)

    return {
        "retry_count": retry_num,
        "search_plan": plan,
        "broadening_history": history,
    }
