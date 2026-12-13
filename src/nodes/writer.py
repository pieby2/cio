"""Structured MarketBrief synthesis, deterministic grounding verification, and Markdown rendering."""

from __future__ import annotations

import json
import re
from typing import Any
from langchain_core.messages import HumanMessage, SystemMessage

from src.llm import get_fast_llm, get_strong_llm, invoke_structured_with_fallback
from src.schemas import MarketBrief
from src.state import AgentState

WRITER_SYSTEM_PROMPT = """You are a senior Customer Success Strategist at Joveo preparing a concise, client-ready Talent Market Brief.
You will receive deterministic `aggregated_metrics` computed from real job postings plus `run_notes` context.

STRICT ACCURACY RULES:
1. NEVER invent, round inconsistently, or extrapolate any number. Every count, percentage, employer name, skill count, and salary figure MUST match `aggregated_metrics` exactly.
2. Use the exact confidence tags supplied in `aggregated_metrics["confidence"]` (`High`, `Medium`, `Low`):
   - Demand & Volume insight -> use `confidence["demand"]` and `evidence_count = counts["relevant"]`
   - Compensation insight -> use `confidence["compensation"]` and `evidence_count = compensation["disclosed_count"]`
   - Skills insight -> use `confidence["skills"]` and `evidence_count = counts["relevant"]`
   - Competition & Geography insight -> use `confidence["demand"]` and `evidence_count = counts["relevant"]`
3. If `aggregated_metrics["compensation"]["sufficient_data"]` is False, explicitly state "Insufficient disclosed salary data" in both the compensation insight and `recommendations.salary_band` — do NOT fabricate a salary range or currency numbers.
4. For `recommendations.top_skills`, choose ONLY skills present in `aggregated_metrics["top_skills"]`.
5. Set `hiring_outlook.rating` to exactly one of: "Favourable", "Competitive", or "Hard to fill", with a sharp one-line reason grounded in posting volume, employer diversity / staffing-agency share, and salary transparency.
6. Keep `summary` to 2-3 crisp sentences suitable for a CSM to hand directly to a client.
"""

_FABRICATED_MONEY_RE = re.compile(r"([$£€₹]\s?\d[\d,]*|\b\d[\d,]{3,}\s?(USD|INR|GBP|EUR|CAD|AUD|LPA)\b)", re.IGNORECASE)


def render_brief_markdown(brief: MarketBrief, metrics: dict[str, Any]) -> str:
    """Render the validated MarketBrief JSON + verified metrics into clean Markdown."""
    counts = metrics.get("counts") or {}
    recency = metrics.get("recency") or {}
    comp = metrics.get("compensation") or {}
    emp_mix = metrics.get("employer_mix") or {}
    top_skills = metrics.get("top_skills") or []
    top_employers = metrics.get("top_employers") or []
    skill_merges = metrics.get("skill_merges_applied") or []
    notes = brief.run_notes

    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Hiring Outlook:** `{brief.hiring_outlook.rating}` — {brief.hiring_outlook.reason}",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        "## Verified Market Snapshot",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Relevant Postings Analyzed | **{counts.get('relevant', 0)}** (of {counts.get('deduped', 0)} unique / {counts.get('raw_fetched', 0)} fetched) |",
        f"| Recency (≤7d / ≤14d / ≤30d) | {recency.get('within_7d', 0)} / {recency.get('within_14d', 0)} / {recency.get('within_30d', 0)} |",
        (
            f"| Employer Mix | {metrics.get('unique_named_employers', 0)} named employers "
            f"({emp_mix.get('direct_employer', 0)} direct, {emp_mix.get('staffing_agency', 0)} staffing agency [{emp_mix.get('agency_share_pct', 0.0)}%]) |"
        ),
        f"| Pay Disclosure Rate | {comp.get('disclosed_pct', 0.0)}% ({comp.get('disclosed_count', 0)}/{counts.get('relevant', 0)} postings; {comp.get('predicted_only_excluded', 0)} Adzuna-predicted excluded) |",
    ]

    if comp.get("sufficient_data"):
        disp_flag = " ⚠️ High dispersion" if comp.get("high_dispersion_warning") else ""
        lines.append(
            f"| Annual Compensation ({comp.get('currency')}) | Median **{comp.get('formatted_median')}** · Middle 50% (P25–P75): **{comp.get('formatted_p25')} – {comp.get('formatted_p75')}**{disp_flag} |"
        )
    else:
        lines.append(
            f"| Annual Compensation ({comp.get('currency')}) | Insufficient disclosed salary data (< 3 non-predicted postings) |"
        )

    lines.extend(["", "## Key Insights"])
    for ins in brief.insights:
        lines.append(
            f"- **[{ins.category} | Confidence: {ins.confidence} | n={ins.evidence_count}]** {ins.finding}"
        )

    lines.extend(["", "## Top Requested Skills (Per-Posting Frequency)"])
    if top_skills:
        lines.append("| Skill | Postings | Share |")
        lines.append("| --- | --- | --- |")
        for sk in top_skills[:10]:
            lines.append(f"| {sk['skill']} | {sk['posting_count']} | {sk['share_pct']}% |")
    else:
        lines.append("_No skill tags extracted due to sparse or zero relevant postings._")

    if top_employers:
        lines.extend(["", "## Top Hiring Employers"])
        for emp in top_employers[:6]:
            lines.append(f"- **{emp['company']}**: {emp['posting_count']} postings")

    lines.extend(
        [
            "",
            "## Recommendations for Job Description & Campaign",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_title}",
            f"- **Recommended Salary Band:** {brief.recommendations.salary_band}",
            f"- **Lead Skills:** {', '.join(brief.recommendations.top_skills) if brief.recommendations.top_skills else 'N/A'}",
            f"- **Ad Strategy:** {brief.recommendations.ad_strategy_note}",
            "",
            "## Run Notes & Audit Trail",
            f"- **Postings Fetched / Deduplicated / Relevant:** {notes.postings_fetched} / {notes.postings_deduped} / {notes.postings_relevant}",
            f"- **Clarifying Questions Asked:** {'; '.join(notes.questions_asked) if notes.questions_asked else 'None (request was clear)'}",
            f"- **User Clarification Answers:** {'; '.join(notes.answers_given) if notes.answers_given else 'N/A'}",
            f"- **Search Broadening Steps:** {'; '.join(notes.broadening_steps) if notes.broadening_steps else 'None'}",
            f"- **Salary & Currency Notes:** {notes.currency_and_salary_notes}",
            f"- **Assumptions:** {'; '.join(notes.assumptions) if notes.assumptions else 'None'}",
        ]
    )
    if skill_merges:
        lines.append(f"- **Skill Variants Merged:** {', '.join(skill_merges[:12])}")
    if notes.api_warnings:
        lines.append(f"- **API Warnings:** {'; '.join(notes.api_warnings)}")

    lines.append("")
    return "\n".join(lines)


def write_brief(state: AgentState) -> dict[str, Any]:
    """Synthesize the structured MarketBrief JSON and render Markdown report."""
    parsed = state.get("parsed_request") or {}
    metrics = state.get("aggregated_metrics") or {}
    compact_metrics = {k: v for k, v in metrics.items() if k != "evidence_index"}

    questions = state.get("clarifying_questions") or []
    answers_raw = state.get("clarification_answers")
    answers = [answers_raw] if answers_raw else []
    broadening = state.get("broadening_history") or []
    assumptions = state.get("assumptions") or []
    warnings = state.get("api_warnings") or []
    prior_errors = state.get("verification_errors") or []

    payload = {
        "raw_request": state.get("raw_request"),
        "parsed_request": parsed,
        "aggregated_metrics": compact_metrics,
        "clarification": {
            "questions_asked": questions,
            "answers_given": answers,
        },
        "broadening_steps": broadening,
        "assumptions": assumptions,
        "api_warnings": warnings,
    }

    prompt_text = f"Generate the MarketBrief JSON from this verified data:\n{json.dumps(payload, indent=2)}"
    if prior_errors:
        prompt_text += (
            "\n\nFIX THESE GROUNDING VERIFICATION ERRORS FROM THE PREVIOUS DRAFT:\n- "
            + "\n- ".join(prior_errors)
        )

    brief: MarketBrief = invoke_structured_with_fallback(
        MarketBrief,
        [
            SystemMessage(content=WRITER_SYSTEM_PROMPT),
            HumanMessage(content=prompt_text),
        ],
        primary_llm=get_strong_llm(temperature=0.1),
        fallback_llm=get_fast_llm(temperature=0.1),
    )

    counts = metrics.get("counts") or {}
    comp = metrics.get("compensation") or {}
    brief.role = parsed.get("role") or brief.role
    brief.location = parsed.get("location") or brief.location or parsed.get("country_code", "").upper()
    brief.country_code = parsed.get("country_code") or brief.country_code
    brief.currency = comp.get("currency") or parsed.get("currency") or brief.currency

    brief.run_notes.questions_asked = questions
    brief.run_notes.answers_given = answers
    brief.run_notes.postings_fetched = int(counts.get("raw_fetched", 0))
    brief.run_notes.postings_deduped = int(counts.get("deduped", 0))
    brief.run_notes.postings_relevant = int(counts.get("relevant", 0))
    brief.run_notes.broadening_steps = broadening
    brief.run_notes.assumptions = list(dict.fromkeys(assumptions + brief.run_notes.assumptions))
    brief.run_notes.api_warnings = warnings

    norm_notes = comp.get("normalization_notes") or []
    predicted_excl = comp.get("predicted_only_excluded", 0)
    salary_note_parts = [
        f"Target currency: {brief.currency} (annualized).",
        f"Excluded {predicted_excl} Adzuna predicted-salary postings from disclosed pay statistics.",
    ]
    if norm_notes:
        salary_note_parts.extend(norm_notes)
    brief.run_notes.currency_and_salary_notes = " ".join(salary_note_parts)

    brief_json = brief.model_dump()
    brief_md = render_brief_markdown(brief, metrics)

    return {
        "market_brief_json": brief_json,
        "market_brief_md": brief_md,
    }


def verify_market_brief(brief_dict: dict[str, Any], metrics: dict[str, Any]) -> list[str]:
    """Deterministically verify that the LLM-written brief aligns with aggregated_metrics."""
    errors: list[str] = []
    counts = metrics.get("counts") or {}
    comp = metrics.get("compensation") or {}
    conf_map = metrics.get("confidence") or {}
    top_skills = metrics.get("top_skills") or []

    relevant_n = int(counts.get("relevant", 0))
    disclosed_n = int(comp.get("disclosed_count", 0))

    # 1. Recommendation skills must trace back to extracted top_skills
    known_skills = {str(s.get("skill", "")).strip().lower() for s in top_skills}
    rec = brief_dict.get("recommendations") or {}
    if relevant_n > 0 and known_skills:
        for sk in rec.get("top_skills") or []:
            if str(sk).strip().lower() not in known_skills:
                errors.append(
                    f"Recommended skill '{sk}' is not present in aggregated_metrics['top_skills']."
                )

    # 2. Insufficient salary data check
    salary_band = str(rec.get("salary_band") or "")
    if not comp.get("sufficient_data", False):
        if "insufficient" not in salary_band.lower() and _FABRICATED_MONEY_RE.search(salary_band):
            errors.append(
                "recommendations.salary_band includes numeric pay figures despite insufficient disclosed salary data."
            )

    # 3. Insight confidence & evidence count alignment
    expected_conf_by_cat = {
        "Demand & Volume": conf_map.get("demand"),
        "Competition & Geography": conf_map.get("demand"),
        "Skills": conf_map.get("skills"),
        "Compensation": conf_map.get("compensation"),
    }
    for ins in brief_dict.get("insights") or []:
        cat = ins.get("category")
        exp_conf = expected_conf_by_cat.get(cat)
        if exp_conf and ins.get("confidence") != exp_conf:
            errors.append(
                f"Insight '{cat}' confidence '{ins.get('confidence')}' does not match metric confidence '{exp_conf}'."
            )
        ev_count = int(ins.get("evidence_count", 0))
        if ev_count > relevant_n:
            errors.append(
                f"Insight '{cat}' evidence_count ({ev_count}) exceeds relevant postings ({relevant_n})."
            )
        if cat == "Compensation" and ev_count != disclosed_n and ev_count != relevant_n:
            errors.append(
                f"Compensation insight evidence_count ({ev_count}) should match disclosed_count ({disclosed_n})."
            )

    return errors


def verify_brief(state: AgentState) -> dict[str, Any]:
    """Guardrail node validating numeric grounding; retries once or deterministically repairs."""
    brief_dict = dict(state.get("market_brief_json") or {})
    metrics = state.get("aggregated_metrics") or {}
    errors = verify_market_brief(brief_dict, metrics)
    retry_count = int(state.get("brief_retry_count", 0))

    if errors and retry_count < 1:
        return {
            "verification_errors": errors,
            "brief_retry_count": retry_count + 1,
        }

    # Final deterministic repair safeguard if retry already exhausted (or mocked output mismatched)
    if errors:
        conf_map = metrics.get("confidence") or {}
        comp = metrics.get("compensation") or {}
        counts = metrics.get("counts") or {}
        top_skills = metrics.get("top_skills") or []

        expected_conf_by_cat = {
            "Demand & Volume": conf_map.get("demand", "Low"),
            "Competition & Geography": conf_map.get("demand", "Low"),
            "Skills": conf_map.get("skills", "Low"),
            "Compensation": conf_map.get("compensation", "Low"),
        }
        for ins in brief_dict.get("insights") or []:
            cat = ins.get("category")
            if cat in expected_conf_by_cat:
                ins["confidence"] = expected_conf_by_cat[cat]
            if cat == "Compensation":
                ins["evidence_count"] = int(comp.get("disclosed_count", 0))
            elif int(ins.get("evidence_count", 0)) > int(counts.get("relevant", 0)):
                ins["evidence_count"] = int(counts.get("relevant", 0))

        rec = brief_dict.get("recommendations") or {}
        if not comp.get("sufficient_data", False):
            rec["salary_band"] = "Insufficient disclosed salary data"
        if top_skills:
            known = {str(s["skill"]).lower(): s["skill"] for s in top_skills}
            filtered_skills = [known[s.lower()] for s in (rec.get("top_skills") or []) if s.lower() in known]
            rec["top_skills"] = filtered_skills or [s["skill"] for s in top_skills[:5]]

        repaired_brief = MarketBrief.model_validate(brief_dict)
        repaired_md = render_brief_markdown(repaired_brief, metrics)
        return {
            "verification_errors": [],
            "market_brief_json": repaired_brief.model_dump(),
            "market_brief_md": repaired_md,
            "assumptions": ["Applied deterministic grounding repair after verification check."],
        }

    return {"verification_errors": []}
