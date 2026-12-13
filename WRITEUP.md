# Architecture & Engineering Reflection — Talent Market Scout Agent

## 1. Architecture
The agent is built as an explicit LangGraph `StateGraph` backed by a typed `AgentState` (`src/state.py`) and Pydantic v2 output schemas (`src/schemas.py`). Its central engineering choice is separating **semantic reasoning** (handled by `gpt-4o` and `gpt-4o-mini`) from **quantitative aggregation** (handled in pure Python). Asking an LLM to count skills or compute salary percentiles across 200+ postings introduces silent arithmetic drift that fails auditability. Instead, `fetch_agent` uses LangChain `@tool` calling (`search_jobs` on Adzuna, with zero-key `search_remote_jobs` fallback on quota/API errors) to retrieve up to 250 postings—updating `raw_postings` via LangGraph `Command` so raw descriptions never bloat the tool-calling context—and `dedupe_and_filter` collapses duplicates by ID, URL path, and `(company, title, location)` fingerprint. When postings pass retrieval, `route_after_dedupe` uses LangGraph's `Send` API to fan out chunks of 25 postings to parallel `analyze_batch` nodes, reducing per-posting relevance, `direct_employer` vs. `staffing_agency` classification, and canonicalized skills into `batch_extractions` (`operator.add`). Next, `aggregate_metrics` optionally merges top-35 skill variants before deterministically computing recency, employer mix, annual normalized pay (median, P25–P75, IQR dispersion flags), posting-level `evidence_index` lineage, and `High`/`Medium`/`Low` confidence tags. Finally, `write_brief` drafts the `MarketBrief` and `verify_brief` deterministically checks every number, confidence tag, and skill recommendation against `aggregated_metrics`, triggering one corrective retry or deterministic repair before `END`.

## 2. Human-in-the-Loop (HITL)
Two explicit conditional routing gates live in the graph:
1. **Ambiguity gate (`route_after_intake`):** `intake_and_assess` checks whether both role discipline and geographic scope are actionable, while loading/saving `preferred_currency` in LangGraph's `InMemoryStore` keyed by `user_id`. Clear requests (e.g., *"Data Analyst, Bangalore"*) bypass clarification directly; ambiguous requests (e.g., *"Engineer, Texas"*) route to `clarify_with_user`.
2. **Retrieval sufficiency gate (`route_after_dedupe`):** If fewer than 15 unique postings are found for a supported country, `broaden_search` widens title variants (stripping seniority) and recency/geography at most twice (`retry_count <= 2`) before proceeding gracefully with `Low` confidence.

Because LangGraph replays an interrupted node from its first line upon `Command(resume=...)`, `clarify_with_user` (and the optional `confirm_plan` gate) are isolated in dedicated nodes containing **zero LLM calls**. Using `MemorySaver` and a persistent `thread_id`, pausing and resuming preserves exact state without duplicate API calls, and `clarification_done = True` prevents infinite loops even when a user supplies a vague reply like *"any"*.

## 3. Failure Modes
Being candid about real-world limitations:
- **Adzuna description truncation:** Adzuna's search API returns short job snippets rather than full HTML descriptions, meaning specialized secondary skills mentioned lower in a JD can be undercounted.
- **Salary selection bias & heuristics:** Filtering out `salary_is_predicted == "1"` prevents synthetic Adzuna estimates from polluting compensation bands, but remaining disclosed salaries may skew upward where pay transparency is selective. Heuristic annualization (e.g., distinguishing monthly vs. annual INR) can misclassify edge-case numbers lacking explicit unit keywords.
- **Staffing firm syndication:** While `(company, title, location)` fingerprinting deduplicates identical reposts, multiple recruiting agencies posting the same anonymous client opening still count as separate listings.
- **Static FX & LLM relevance boundary:** Cross-currency normalization relies on static reference rates, and borderline relevance calls (e.g., *Analytics Engineer* vs. *Data Analyst*) depend on the fast extraction model's interpretation.

## 4. What's Next
With additional time, I would prioritize four upgrades:
1. **Durable persistence:** Swap `MemorySaver` and `InMemoryStore` for `PostgresSaver` and `PostgresStore` so paused client sessions and CSM preferences survive process restarts.
2. **Multi-source job ingestion & full-JD fetching:** Add secondary feeds (e.g., Greenhouse/Lever public boards or SerpAPI) and fetch full job descriptions for deeper skill extraction.
3. **Live FX & automated evaluations:** Pull daily FX rates and build a LangSmith evaluation suite measuring relevance precision, skill F1, and zero numerical drift across 20+ benchmark roles and geographies.
4. **Streaming progress & deployment:** Stream node-by-node progress events in the Streamlit UI and deploy behind authenticated CSM workspace sessions.
