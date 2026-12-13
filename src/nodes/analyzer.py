"""Parallel batch analysis (Map) and deterministic Python aggregation (Reduce)."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import re
from typing import Any
import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage

from src import config
from src.llm import get_fast_llm, get_strong_llm, invoke_structured_with_fallback
from src.schemas import BatchExtractionResult, PostingExtraction, SkillMergeMap
from src.state import AgentState

BATCH_SYSTEM_PROMPT = """You are analyzing a batch of job postings for a specific target hiring request.
For EACH posting in the input list (identified by its exact `id`), output a `PostingExtraction`:
1. `posting_id`: Copy the exact `id` string.
2. `is_relevant`: True if the posting genuinely matches the target role/discipline (e.g., if the target is 'Software Engineer', mark 'Civil Engineer' or 'Sales Engineer' as False; if target is 'Data Analyst', mark 'Data Entry Clerk' as False).
3. `relevance_reason`: Brief 5-12 word reason.
4. `employer_type`: Classify the hiring organization:
   - 'staffing_agency' if it is a recruiting firm, staffing agency, headhunter, or talent consultancy hiring on behalf of an unnamed client (e.g., Robert Half, Randstad, TEKsystems, Hays, Michael Page, Manpower, Talent Acquisition / Staffing firms).
   - 'direct_employer' if it is a direct product, enterprise, or services company hiring for its own team.
   - 'unknown' if unclear.
5. `skills`: List of distinct hard/technical/domain skills explicitly requested in the title or description.
   - Count each skill AT MOST ONCE per posting.
   - Normalize to clean canonical names (e.g., 'SQL', 'Python', 'PostgreSQL', 'Power BI', 'Tableau', 'Excel', 'AWS', 'GCP', 'Azure', 'Kubernetes', 'Docker', 'Spark', 'dbt').
   - Omit generic soft traits like 'hardworking' or 'team player'.
"""

SKILL_MERGE_SYSTEM_PROMPT = """You are normalizing a list of unique skill tags extracted from job postings.
Only merge genuine spelling, morphological, or sub-variant equivalents that refer to the SAME core skill
(for example: 'Data Analytics' -> 'Data Analysis', 'Cloud-native' -> 'Cloud', 'AI Agents' -> 'AI',
'Postgres' -> 'PostgreSQL', 'K8s' -> 'Kubernetes').
Do NOT merge distinct technologies (keep 'Python' and 'SQL' and 'Power BI' and 'Tableau' separate).
Return ONLY pairs where raw_skill should be renamed to a canonical_skill present in the list or cleaner standard form.
"""

_HOURLY_RE = re.compile(r"\b(per hour|hourly|/hr|/hour|an hour)\b", re.IGNORECASE)
_DAILY_RE = re.compile(r"\b(per day|daily|/day|a day)\b", re.IGNORECASE)
_MONTHLY_RE = re.compile(r"\b(per month|monthly|/month|/mo|p\.m\.|a month)\b", re.IGNORECASE)
_ANNUAL_RE = re.compile(r"\b(per annum|per year|annual|annually|/yr|/year|p\.a\.|lpa)\b", re.IGNORECASE)

_STAFFING_AGENCY_RE = re.compile(
    r"\b(staffing|recruiting|recruitment|headhunter|manpower|randstad|robert half|"
    r"teksystems|apex systems|kforce|michael page|hays|adecco|kelly services|"
    r"insight global|allegis|collabera|experis|talent\s+solutions)\b",
    re.IGNORECASE,
)


def _infer_employer_type(company: str, llm_label: str) -> str:
    """Combine LLM employer classification with unambiguous staffing-agency keyword check."""
    if llm_label in ("direct_employer", "staffing_agency"):
        if _STAFFING_AGENCY_RE.search(company or ""):
            return "staffing_agency"
        return llm_label
    if _STAFFING_AGENCY_RE.search(company or ""):
        return "staffing_agency"
    return "unknown"


def analyze_batch(batch_input: dict[str, Any]) -> dict[str, Any]:
    """Map node executed in parallel via LangGraph Send API for a chunk of postings."""
    postings = batch_input.get("postings") or []
    if not postings:
        return {"batch_extractions": []}

    role = batch_input.get("role", "")
    location = batch_input.get("location", "")
    seniority = batch_input.get("seniority")
    work_mode = batch_input.get("work_mode", "unspecified")

    formatted_items: list[str] = []
    for p in postings:
        desc = str(p.get("description") or "")[: config.DESCRIPTION_CHAR_LIMIT]
        formatted_items.append(
            f"---\n"
            f"id: {p.get('id')}\n"
            f"title: {p.get('title')}\n"
            f"company: {p.get('company')}\n"
            f"location: {p.get('location')}\n"
            f"description: {desc}\n"
        )

    human_prompt = (
        f"Target hiring request:\n"
        f"- Role: {role}\n"
        f"- Location: {location}\n"
        f"- Seniority: {seniority or 'any'}\n"
        f"- Work mode: {work_mode}\n\n"
        f"Analyze these {len(postings)} postings:\n"
        + "\n".join(formatted_items)
    )

    try:
        result: BatchExtractionResult = invoke_structured_with_fallback(
            BatchExtractionResult,
            [
                SystemMessage(content=BATCH_SYSTEM_PROMPT),
                HumanMessage(content=human_prompt),
            ],
            primary_llm=get_fast_llm(),
            fallback_llm=get_strong_llm(),
        )
        extracted_by_id = {e.posting_id: e for e in result.extractions}
    except Exception as exc:
        extracted_by_id = {
            str(p.get("id")): PostingExtraction(
                posting_id=str(p.get("id")),
                is_relevant=True,
                relevance_reason=f"Batch extraction fallback ({exc.__class__.__name__})",
                employer_type="unknown",
                skills=[],
            )
            for p in postings
        }

    normalized_records: list[dict[str, Any]] = []
    for p in postings:
        pid = str(p.get("id"))
        company = str(p.get("company") or "")
        ext = extracted_by_id.get(pid)
        if ext is None:
            normalized_records.append(
                {
                    "posting_id": pid,
                    "is_relevant": True,
                    "relevance_reason": "Defaulted relevant (omitted by extractor)",
                    "employer_type": _infer_employer_type(company, "unknown"),
                    "skills": [],
                }
            )
            continue

        seen_skills: set[str] = set()
        clean_skills: list[str] = []
        for raw_skill in ext.skills:
            canon = config.canonicalize_skill(raw_skill)
            if canon and canon not in seen_skills:
                seen_skills.add(canon)
                clean_skills.append(canon)

        normalized_records.append(
            {
                "posting_id": pid,
                "is_relevant": ext.is_relevant,
                "relevance_reason": ext.relevance_reason,
                "employer_type": _infer_employer_type(company, ext.employer_type),
                "skills": clean_skills,
            }
        )

    return {"batch_extractions": normalized_records}


def _build_dynamic_skill_merge_map(skill_strings: list[str]) -> dict[str, str]:
    """Run a single lightweight LLM pass over top unique skills to merge remaining aliases."""
    if len(skill_strings) < 5:
        return {}
    try:
        result: SkillMergeMap = invoke_structured_with_fallback(
            SkillMergeMap,
            [
                SystemMessage(content=SKILL_MERGE_SYSTEM_PROMPT),
                HumanMessage(
                    content="Normalize genuine variants in this extracted skill list:\n"
                    + ", ".join(skill_strings[:35])
                ),
            ],
            primary_llm=get_fast_llm(),
            fallback_llm=get_strong_llm(),
        )
        return {
            pair.raw_skill.strip(): pair.canonical_skill.strip()
            for pair in result.mappings
            if pair.raw_skill.strip()
            and pair.canonical_skill.strip()
            and pair.raw_skill.strip() != pair.canonical_skill.strip()
        }
    except Exception:
        return {}


def _normalize_salary_to_annual(
    raw_min: Any,
    raw_max: Any,
    description: str,
    title: str,
    source_currency: str,
    target_currency: str,
) -> tuple[float | None, str | None]:
    """Convert raw salary bounds to an annual figure in target_currency.

    Returns (annual_midpoint_in_target_currency, rule_note_or_None).
    Returns (None, reason) if missing or obvious outlier.
    """
    vals: list[float] = []
    for v in (raw_min, raw_max):
        if v is not None:
            try:
                f = float(v)
                if f > 0:
                    vals.append(f)
            except (TypeError, ValueError):
                continue

    if not vals:
        return None, None

    midpoint = sum(vals) / len(vals)
    text = f"{title} {description}"
    src = (source_currency or "USD").upper()
    rule_note: str | None = None

    if _HOURLY_RE.search(text) or (src != "INR" and midpoint < 250) or (src == "INR" and midpoint < 2000):
        annual_src = midpoint * 2080.0
        rule_note = f"Annualized hourly figures via x2,080 hrs ({src})."
    elif _DAILY_RE.search(text) or (src != "INR" and 250 <= midpoint < 1500):
        annual_src = midpoint * 260.0
        rule_note = f"Annualized daily figures via x260 days ({src})."
    elif _MONTHLY_RE.search(text) or (
        src != "INR" and 1500 <= midpoint < 12000 and not _ANNUAL_RE.search(text)
    ) or (
        src == "INR" and 10000 <= midpoint < 150000 and not _ANNUAL_RE.search(text)
    ):
        annual_src = midpoint * 12.0
        rule_note = f"Annualized monthly figures via x12 months ({src})."
    else:
        annual_src = midpoint

    usd_equiv, _ = config.convert_currency(annual_src, src, "USD")
    if usd_equiv < 2000.0 or usd_equiv > 1_000_000.0:
        return None, f"Excluded outlier salary (~${usd_equiv:,.0f} USD equiv)."

    annual_target, converted = config.convert_currency(annual_src, src, target_currency)
    if converted:
        fx_note = f"Converted {src} salaries to {target_currency} using reference FX rates."
        rule_note = f"{rule_note} {fx_note}".strip() if rule_note else fx_note

    return annual_target, rule_note


def _parse_created_dt(raw_created: str) -> datetime | None:
    if not raw_created:
        return None
    try:
        cleaned = raw_created.replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _compute_confidence(
    relevant_count: int,
    disclosed_salary_count: int,
    retry_count: int,
    dimension: str,
) -> str:
    """Assign deterministic High / Medium / Low confidence based on documented thresholds."""
    if retry_count >= 2 or relevant_count < config.MEDIUM_CONFIDENCE_MIN_POSTINGS:
        return "Low"

    if dimension == "compensation":
        if (
            relevant_count >= config.HIGH_CONFIDENCE_MIN_POSTINGS
            and disclosed_salary_count >= config.HIGH_CONFIDENCE_MIN_SALARIES
            and retry_count == 0
        ):
            return "High"
        if disclosed_salary_count >= config.MEDIUM_CONFIDENCE_MIN_SALARIES:
            return "Medium"
        return "Low"

    if relevant_count >= config.HIGH_CONFIDENCE_MIN_POSTINGS and retry_count == 0:
        return "High"
    return "Medium"


def compute_aggregated_metrics(
    deduped_postings: list[dict[str, Any]],
    batch_extractions: list[dict[str, Any]],
    raw_postings_count: int,
    target_currency: str,
    retry_count: int,
    now: datetime | None = None,
    skill_alias_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Pure deterministic Python aggregation over postings, per-posting tags, and evidence lineage."""
    ref_now = now or datetime.now(timezone.utc)
    extraction_by_id = {str(e.get("posting_id")): e for e in batch_extractions}
    alias_map = skill_alias_map or {}

    relevant_postings: list[dict[str, Any]] = []
    filtered_out_count = 0
    for p in deduped_postings:
        pid = str(p.get("id"))
        ext = extraction_by_id.get(pid)
        is_rel = ext.get("is_relevant", True) if ext else True
        if is_rel:
            raw_skills = ext.get("skills", []) if ext else []
            # Apply dynamic alias map and re-dedupe per posting so merged skills never double-count
            merged_skills: list[str] = []
            seen_merged: set[str] = set()
            for sk in raw_skills:
                mapped = alias_map.get(sk, sk)
                if mapped and mapped not in seen_merged:
                    seen_merged.add(mapped)
                    merged_skills.append(mapped)
            emp_type = ext.get("employer_type", "unknown") if ext else "unknown"
            emp_type = _infer_employer_type(str(p.get("company") or ""), emp_type)
            relevant_postings.append({**p, "_skills": merged_skills, "_employer_type": emp_type})
        else:
            filtered_out_count += 1

    relevant_count = len(relevant_postings)

    # 1. Demand, Recency & Employer Mix (Direct vs. Staffing Agency)
    within_7d = 0
    within_14d = 0
    within_30d = 0
    older_30d = 0
    unknown_date = 0
    employer_counter: Counter[str] = Counter()
    employer_posts_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    employer_type_counter: Counter[str] = Counter()

    for p in relevant_postings:
        comp = str(p.get("company") or "Unknown").strip()
        etype = p.get("_employer_type", "unknown")
        employer_type_counter[etype] += 1

        if comp and comp.lower() != "unknown":
            employer_counter[comp] += 1
            if len(employer_posts_by_name[comp]) < 5:
                employer_posts_by_name[comp].append(
                    {
                        "id": p.get("id"),
                        "title": p.get("title"),
                        "location": p.get("location"),
                        "employer_type": etype,
                        "redirect_url": p.get("redirect_url"),
                    }
                )

        dt = _parse_created_dt(str(p.get("created") or ""))
        if dt is None:
            unknown_date += 1
        else:
            age = ref_now - dt
            if age <= timedelta(days=7):
                within_7d += 1
            if age <= timedelta(days=14):
                within_14d += 1
            if age <= timedelta(days=30):
                within_30d += 1
            if age > timedelta(days=30):
                older_30d += 1

    top_employers = [
        {"company": name, "posting_count": count}
        for name, count in employer_counter.most_common(10)
    ]
    top_employer_postings = {
        emp["company"]: employer_posts_by_name[emp["company"]]
        for emp in top_employers[:6]
    }

    agency_count = employer_type_counter["staffing_agency"]
    direct_count = employer_type_counter["direct_employer"]
    unknown_emp_count = employer_type_counter["unknown"]
    employer_mix = {
        "direct_employer": direct_count,
        "staffing_agency": agency_count,
        "unknown": unknown_emp_count,
        "agency_share_pct": round((agency_count / relevant_count) * 100.0, 1) if relevant_count else 0.0,
    }

    # 2. Compensation (filter out salary_is_predicted == "1") + Evidence Lineage
    disclosed_annual: list[float] = []
    disclosed_records: list[dict[str, Any]] = []
    excluded_outliers: list[dict[str, Any]] = []
    predicted_only_count = 0
    normalization_notes: list[str] = []
    seen_notes: set[str] = set()

    for p in relevant_postings:
        is_predicted = str(p.get("salary_is_predicted", "0")) == "1"
        has_bounds = p.get("salary_min") is not None or p.get("salary_max") is not None

        if is_predicted:
            if has_bounds:
                predicted_only_count += 1
            continue

        if has_bounds:
            annual_val, note = _normalize_salary_to_annual(
                raw_min=p.get("salary_min"),
                raw_max=p.get("salary_max"),
                description=str(p.get("description") or ""),
                title=str(p.get("title") or ""),
                source_currency=str(p.get("source_currency") or target_currency),
                target_currency=target_currency,
            )
            if note and note not in seen_notes:
                seen_notes.add(note)
                normalization_notes.append(note)
            if annual_val is not None:
                disclosed_annual.append(annual_val)
                disclosed_records.append(
                    {
                        "id": p.get("id"),
                        "title": p.get("title"),
                        "company": p.get("company"),
                        "location": p.get("location"),
                        "raw_min": p.get("salary_min"),
                        "raw_max": p.get("salary_max"),
                        "source_currency": p.get("source_currency") or target_currency,
                        "annualized_target": round(annual_val, 0),
                        "redirect_url": p.get("redirect_url"),
                    }
                )
            elif note:
                if len(excluded_outliers) < 10:
                    excluded_outliers.append(
                        {
                            "id": p.get("id"),
                            "title": p.get("title"),
                            "company": p.get("company"),
                            "reason": note,
                        }
                    )

    disclosed_records.sort(key=lambda r: r["annualized_target"])
    disclosed_count = len(disclosed_annual)
    disclosed_pct = round((disclosed_count / relevant_count) * 100.0, 1) if relevant_count else 0.0

    sufficient_salary = disclosed_count >= config.MIN_DISCLOSED_SALARIES_FOR_BAND
    if sufficient_salary:
        arr = np.array(disclosed_annual, dtype=float)
        p25 = float(np.percentile(arr, 25))
        median = float(np.percentile(arr, 50))
        p75 = float(np.percentile(arr, 75))
        min_sal = float(np.min(arr))
        max_sal = float(np.max(arr))
        dispersion_ratio = round((p75 - p25) / median, 2) if median > 0 else 0.0
        high_dispersion = dispersion_ratio >= 1.5
        if high_dispersion:
            disp_note = (
                f"Wide salary dispersion detected (IQR {dispersion_ratio:.1f}x median); "
                "upper or lower bands may mix seniority tiers."
            )
            normalization_notes.append(disp_note)

        salary_stats = {
            "sufficient_data": True,
            "currency": target_currency,
            "period": "annual",
            "disclosed_count": disclosed_count,
            "disclosed_pct": disclosed_pct,
            "predicted_only_excluded": predicted_only_count,
            "p25": round(p25, 0),
            "median": round(median, 0),
            "p75": round(p75, 0),
            "min": round(min_sal, 0),
            "max": round(max_sal, 0),
            "dispersion_ratio": dispersion_ratio,
            "high_dispersion_warning": high_dispersion,
            "formatted_p25": config.format_currency_amount(p25, target_currency),
            "formatted_median": config.format_currency_amount(median, target_currency),
            "formatted_p75": config.format_currency_amount(p75, target_currency),
            "normalization_notes": normalization_notes,
        }
    else:
        salary_stats = {
            "sufficient_data": False,
            "currency": target_currency,
            "period": "annual",
            "disclosed_count": disclosed_count,
            "disclosed_pct": disclosed_pct,
            "predicted_only_excluded": predicted_only_count,
            "p25": None,
            "median": None,
            "p75": None,
            "min": None,
            "max": None,
            "dispersion_ratio": None,
            "high_dispersion_warning": False,
            "formatted_p25": "Insufficient disclosed salary data",
            "formatted_median": "Insufficient disclosed salary data",
            "formatted_p75": "Insufficient disclosed salary data",
            "normalization_notes": normalization_notes,
        }

    # 3. Skills (counted once per relevant posting) + Evidence Examples
    skill_counter: Counter[str] = Counter()
    skill_examples_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in relevant_postings:
        unique_posting_skills = set(p.get("_skills") or [])
        for sk in unique_posting_skills:
            if sk:
                skill_counter[sk] += 1
                if len(skill_examples_map[sk]) < 5:
                    skill_examples_map[sk].append(
                        {
                            "id": p.get("id"),
                            "title": p.get("title"),
                            "company": p.get("company"),
                            "redirect_url": p.get("redirect_url"),
                        }
                    )

    top_skills = [
        {
            "skill": skill,
            "posting_count": count,
            "share_pct": round((count / relevant_count) * 100.0, 1) if relevant_count else 0.0,
        }
        for skill, count in skill_counter.most_common(15)
    ]
    top_skill_examples = {
        sk["skill"]: skill_examples_map[sk["skill"]]
        for sk in top_skills[:10]
    }

    # 4. Confidence tags
    confidence = {
        "demand": _compute_confidence(relevant_count, disclosed_count, retry_count, "demand"),
        "compensation": _compute_confidence(relevant_count, disclosed_count, retry_count, "compensation"),
        "skills": _compute_confidence(relevant_count, disclosed_count, retry_count, "skills"),
    }

    sample_titles = [
        {
            "title": p.get("title"),
            "company": p.get("company"),
            "location": p.get("location"),
        }
        for p in relevant_postings[:8]
    ]

    merges_applied = [f"{k} -> {v}" for k, v in sorted(alias_map.items())]

    return {
        "counts": {
            "raw_fetched": raw_postings_count,
            "deduped": len(deduped_postings),
            "filtered_out_irrelevant": filtered_out_count,
            "relevant": relevant_count,
        },
        "recency": {
            "within_7d": within_7d,
            "within_14d": within_14d,
            "within_30d": within_30d,
            "older_than_30d": older_30d,
            "unknown_date": unknown_date,
        },
        "top_employers": top_employers,
        "unique_named_employers": len(employer_counter),
        "employer_mix": employer_mix,
        "compensation": salary_stats,
        "top_skills": top_skills,
        "skill_merges_applied": merges_applied,
        "confidence": confidence,
        "sample_postings": sample_titles,
        "evidence_index": {
            "disclosed_salaries": disclosed_records[:50],
            "excluded_outliers": excluded_outliers,
            "top_employer_postings": top_employer_postings,
            "skill_examples": top_skill_examples,
        },
    }


def aggregate_metrics(state: AgentState) -> dict[str, Any]:
    """LangGraph Reduce node: optional dynamic skill merge + deterministic Python aggregation."""
    parsed = state.get("parsed_request") or {}
    target_currency = (
        state.get("preferred_currency") or parsed.get("currency") or "USD"
    ).upper()
    batch_extractions = state.get("batch_extractions") or []

    # Collect raw extracted skill frequency to run optional 2nd-pass merge on top 35 skills
    raw_skill_freq: Counter[str] = Counter()
    for ext in batch_extractions:
        if ext.get("is_relevant", True):
            for sk in set(ext.get("skills") or []):
                if sk:
                    raw_skill_freq[sk] += 1
    top_unique_skills = [sk for sk, _ in raw_skill_freq.most_common(35)]
    alias_map = _build_dynamic_skill_merge_map(top_unique_skills)

    metrics = compute_aggregated_metrics(
        deduped_postings=state.get("deduped_postings") or [],
        batch_extractions=batch_extractions,
        raw_postings_count=len(state.get("raw_postings") or []),
        target_currency=target_currency,
        retry_count=state.get("retry_count", 0),
        skill_alias_map=alias_map,
    )
    return {"aggregated_metrics": metrics}
