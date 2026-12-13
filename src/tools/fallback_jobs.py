"""Zero-key remote jobs fallback tool (Remotive public API) for API outage/quota resilience."""

from __future__ import annotations

import re
from typing import Annotated, Any
import httpx
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.types import Command

REMOTIVE_API_URL = "https://remotive.com/api/remote-jobs"
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", text or "")).strip()


def fetch_remotive_jobs(
    query: str,
    limit: int = 50,
    client: httpx.Client | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fetch remote job postings from Remotive's public zero-key API as a documented fallback."""
    warnings: list[str] = []
    postings: list[dict[str, Any]] = []

    owns_client = client is None
    http_client = client or httpx.Client(timeout=10.0)
    try:
        resp = http_client.get(
            REMOTIVE_API_URL,
            params={"search": query, "limit": max(1, min(int(limit), 50))},
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        warnings.append(f"Remotive fallback request failed for '{query}': {exc}")
        return [], warnings
    finally:
        if owns_client:
            http_client.close()

    for job in data.get("jobs") or []:
        postings.append(
            {
                "id": f"remotive-{job.get('id', '')}",
                "title": str(job.get("title", "")).strip(),
                "company": str(job.get("company_name", "")).strip() or "Unknown",
                "location": str(job.get("candidate_required_location", "Remote")).strip() or "Remote",
                "area": ["Remote"],
                "created": str(job.get("publication_date", "")).strip(),
                "salary_min": None,
                "salary_max": None,
                "salary_is_predicted": "0",
                "contract_time": job.get("job_type"),
                "contract_type": None,
                "category": str(job.get("category", "")).strip(),
                "redirect_url": str(job.get("url", "")).strip(),
                "description": _strip_html(str(job.get("description", "")))[:2000],
                "country_code": "remote",
                "source_currency": "USD",
                "source_provider": "remotive_fallback",
            }
        )

    if postings:
        warnings.append(
            f"Used zero-key Remotive fallback API for remote query '{query}' ({len(postings)} postings)."
        )
    return postings, warnings


@tool
def search_remote_jobs(
    query: str,
    tool_call_id: Annotated[str, InjectedToolCallId],
) -> Command:
    """Fallback remote job search (Remotive public API, no API key required).

    Use ONLY when primary Adzuna `search_jobs` hits rate limits/quota errors, when
    the country is unsupported by Adzuna for a remote role, or when Adzuna returns
    zero results on a remote search.
    """
    postings, warnings = fetch_remotive_jobs(query=query)
    summary = (
        f"search_remote_jobs(query={query!r}) fetched {len(postings)} remote fallback postings."
    )
    if warnings:
        summary += f" Notes: {'; '.join(warnings)}"
    return Command(
        update={
            "raw_postings": postings,
            "api_warnings": warnings,
            "messages": [ToolMessage(content=summary, tool_call_id=tool_call_id)],
        }
    )
