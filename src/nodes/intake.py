"""Intake and ambiguity assessment node (with LangGraph Store preference lookup)."""

from __future__ import annotations

from typing import Any
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore

from src import config
from src.llm import invoke_structured_with_fallback
from src.schemas import IntakeAssessment
from src.state import AgentState

INTAKE_SYSTEM_PROMPT = """You are a senior recruiting market analyst intaking a client hiring request.
Your job is to parse the request and decide whether it is clear enough to run a targeted job market search, OR if it needs 1-3 brief clarifying questions first.

Mark is_clear=False ONLY when there is critical ambiguity that would meaningfully change the search results:
1. Generic or multi-discipline role title (e.g., "Engineer", "Analyst", "Consultant", "Developer", "Manager" without a functional/technical qualifier like Software, Mechanical, Data, Financial, Product).
2. Overly broad geography where city vs statewide/countrywide hiring differs dramatically (e.g., "Texas", "California", "India", "UK" without specifying a city/metro or stating "remote / anywhere in <state/country>").
3. Missing role or missing location altogether.

Mark is_clear=True when BOTH the functional role AND a specific city/metro (or explicit "Remote in <country/state>") are clear — e.g., "Data Analyst, Bangalore", "Senior Python Developer, Austin, TX", "Product Manager, London, hybrid".

If is_clear=False:
- Generate 1 to 3 crisp, high-value clarifying questions with concrete options (e.g., "Which engineering discipline are you hiring for (e.g., Software, Mechanical, Civil, Electrical)?").
- Do NOT ask redundant questions for things already stated in the request.

Country code mapping:
- Map the location to a 2-letter lowercase ISO country code supported by Adzuna:
  us, gb, in, ca, au, de, fr, nl, es, it, at, be, ch, sg, nz, pl, br, mx, za, ru.
- Note: Use 'gb' for the United Kingdom / England / London / Manchester.
- If the country is outside that list (e.g., Japan, UAE, Ireland), set country_code='unsupported'.
"""


def intake_and_assess(state: AgentState, *, store: BaseStore) -> dict[str, Any]:
    """Parse raw hiring request, load/save user currency preference from Store, and assess clarity."""
    user_id = state.get("user_id") or "default_user"
    stored_currency: str | None = state.get("preferred_currency")

    if store is not None and not stored_currency:
        item = store.get(("users", user_id), "preferences")
        if item and isinstance(item.value, dict):
            stored_currency = item.value.get("preferred_currency")

    raw_request = state["raw_request"].strip()
    user_prompt = f"Hiring request: {raw_request}"
    if stored_currency:
        user_prompt += f"\nSaved user preferred currency: {stored_currency}"

    assessment: IntakeAssessment = invoke_structured_with_fallback(
        IntakeAssessment,
        [
            SystemMessage(content=INTAKE_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ],
    )

    country_code = (assessment.country_code or "").strip().lower()
    if country_code == "uk":
        country_code = "gb"

    resolved_currency = (
        assessment.currency
        or stored_currency
        or config.COUNTRY_DEFAULT_CURRENCY.get(country_code, "USD")
    ).upper()

    # Persist explicit currency preference to long-term Store if newly specified
    if store is not None and assessment.currency:
        store.put(
            ("users", user_id),
            "preferences",
            {"preferred_currency": assessment.currency.upper()},
        )

    parsed_request = {
        "role": assessment.role.strip(),
        "location": assessment.location.strip(),
        "country_code": country_code,
        "seniority": assessment.seniority,
        "work_mode": assessment.work_mode,
        "currency": resolved_currency,
        "clarity_reason": assessment.clarity_reason,
    }

    assumptions: list[str] = []
    if stored_currency and not assessment.currency:
        assumptions.append(
            f"Applied saved user preference currency '{stored_currency}' from long-term memory."
        )

    questions = assessment.clarifying_questions[:3] if not assessment.is_clear else []

    return {
        "is_clear": assessment.is_clear,
        "clarifying_questions": questions,
        "preferred_currency": resolved_currency,
        "parsed_request": parsed_request,
        "assumptions": assumptions,
    }
