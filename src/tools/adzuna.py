"""Adzuna Jobs API client and LangChain @tool wrapper."""

from __future__ import annotations

from typing import Annotated, Any
import os
import httpx
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.types import Command
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src import config


class RetryableAdzunaError(Exception):
    """Raised on HTTP 429 or 5xx responses to trigger tenacity exponential backoff."""


def _normalize_adzuna_item(item: dict[str, Any], country_code: str) -> dict[str, Any]:
    """Normalize a raw Adzuna job JSON object into a consistent internal dictionary."""
    company_obj = item.get("company") or {}
    location_obj = item.get("location") or {}
    category_obj = item.get("category") or {}

    return {
        "id": str(item.get("id", "")).strip(),
        "title": str(item.get("title", "")).strip(),
        "company": str(company_obj.get("display_name", "")).strip() or "Unknown",
        "location": str(location_obj.get("display_name", "")).strip(),
        "area": location_obj.get("area") or [],
        "created": str(item.get("created", "")).strip(),
        "salary_min": item.get("salary_min"),
        "salary_max": item.get("salary_max"),
        "salary_is_predicted": str(item.get("salary_is_predicted", "0")),
        "contract_time": item.get("contract_time"),
        "contract_type": item.get("contract_type"),
        "category": str(category_obj.get("label", "")).strip(),
        "redirect_url": str(item.get("redirect_url", "")).strip(),
        "description": str(item.get("description", "")).strip(),
        "country_code": country_code,
        "source_currency": config.COUNTRY_DEFAULT_CURRENCY.get(country_code, "USD"),
    }


@retry(
    retry=retry_if_exception_type((RetryableAdzunaError, httpx.TimeoutException, httpx.TransportError)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    reraise=True,
)
def _fetch_single_page(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Execute one Adzuna GET request with retry on 429, 5xx, timeout, and transport errors."""
    response = client.get(url, params=params, timeout=config.ADZUNA_TIMEOUT_SECONDS)
    if response.status_code == 429:
        raise RetryableAdzunaError("Adzuna API rate limit hit (HTTP 429).")
    if response.status_code >= 500:
        raise RetryableAdzunaError(f"Adzuna API server error (HTTP {response.status_code}).")
    response.raise_for_status()
    return response.json()


def fetch_adzuna_pages(
    country_code: str,
    what: str,
    where: str = "",
    max_days_old: int = 30,
    max_pages: int = 2,
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], list[str], int]:
    """Fetch 1..max_pages of Adzuna job postings safely.

    Returns (normalized_postings, warnings, total_available_count).
    Never raises on API errors; catches and records structured warnings instead.
    """
    cc = (country_code or "").strip().lower()
    warnings: list[str] = []

    if cc not in config.SUPPORTED_ADZUNA_COUNTRIES:
        warnings.append(
            f"Country code '{cc or 'unknown'}' is not supported by the Adzuna API. "
            f"Supported codes: {', '.join(sorted(config.SUPPORTED_ADZUNA_COUNTRIES))}."
        )
        return [], warnings, 0

    app_id = config.ADZUNA_APP_ID or os.getenv("ADZUNA_APP_ID", "")
    app_key = config.ADZUNA_APP_KEY or os.getenv("ADZUNA_APP_KEY", "")
    if not app_id or not app_key:
        warnings.append(
            "Adzuna API credentials (ADZUNA_APP_ID / ADZUNA_APP_KEY) are not configured."
        )
        return [], warnings, 0

    capped_pages = max(1, min(int(max_pages), config.MAX_FETCH_PAGES))
    postings: list[dict[str, Any]] = []
    total_count = 0

    owns_client = client is None
    http_client = client or httpx.Client(timeout=config.ADZUNA_TIMEOUT_SECONDS)

    try:
        for page in range(1, capped_pages + 1):
            url = f"{config.ADZUNA_BASE_URL}/{cc}/search/{page}"
            params: dict[str, Any] = {
                "app_id": app_id,
                "app_key": app_key,
                "what": what,
                "results_per_page": config.ADZUNA_RESULTS_PER_PAGE,
                "max_days_old": max(1, int(max_days_old)),
                "content-type": "application/json",
            }
            if where and where.strip():
                params["where"] = where.strip()

            try:
                payload = _fetch_single_page(http_client, url, params)
            except RetryableAdzunaError as exc:
                warnings.append(f"Adzuna transient failure for '{what}' (page {page}): {exc}")
                break
            except httpx.TimeoutException:
                warnings.append(f"Adzuna request timed out for '{what}' (page {page}).")
                break
            except httpx.HTTPStatusError as exc:
                warnings.append(
                    f"Adzuna HTTP {exc.response.status_code} for '{what}' (page {page}): "
                    f"{exc.response.text[:180]}"
                )
                break
            except Exception as exc:
                warnings.append(f"Unexpected Adzuna error for '{what}' (page {page}): {exc}")
                break

            if page == 1:
                total_count = int(payload.get("count") or 0)

            results = payload.get("results") or []
            for item in results:
                postings.append(_normalize_adzuna_item(item, cc))

            if len(results) < config.ADZUNA_RESULTS_PER_PAGE:
                break
    finally:
        if owns_client:
            http_client.close()

    return postings, warnings, total_count


@tool
def search_jobs(
    what: str,
    country_code: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
    where: str = "",
    max_days_old: int = 30,
    max_pages: int = 2,
) -> Command:
    """Search real job postings from the Adzuna Jobs API.

    Args:
        what: Job title or keyword query (e.g., 'Data Analyst').
        country_code: 2-letter lowercase ISO country code (e.g., 'in', 'us', 'gb').
        where: City, metro, or state filter (e.g., 'Bangalore', 'Austin, Texas', or '' for nationwide).
        max_days_old: Maximum age of postings in days (e.g., 30, 60, 90).
        max_pages: Number of 50-result pages to fetch (1 to 5).
    """
    postings, warnings, total_count = fetch_adzuna_pages(
        country_code=country_code,
        what=what,
        where=where,
        max_days_old=max_days_old,
        max_pages=max_pages,
    )

    if warnings and not postings:
        summary = (
            f"search_jobs(what={what!r}, country={country_code!r}, where={where!r}) "
            f"returned 0 postings. Warnings: {'; '.join(warnings)}"
        )
    else:
        summary = (
            f"search_jobs(what={what!r}, country={country_code!r}, where={where!r}, "
            f"max_days_old={max_days_old}, max_pages={max_pages}) fetched {len(postings)} postings "
            f"(Adzuna total reported count: {total_count})."
        )
        if warnings:
            summary += f" Warnings: {'; '.join(warnings)}"

    return Command(
        update={
            "raw_postings": postings,
            "api_warnings": warnings,
            "messages": [ToolMessage(content=summary, tool_call_id=tool_call_id)],
        }
    )
