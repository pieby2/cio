# Talent Market Scout Agent

A human-in-the-loop (HITL) LangGraph & LangChain agent that turns a client hiring request into an evidence-backed talent market brief — covering demand & recency, disclosed compensation (median & middle 50%), canonicalized skills, hiring outlook, and a full audit trail.

## Core Design Principle

This agent splits work cleanly between **LLM semantic reasoning** and **deterministic Python computation**:
- **LLM (`gpt-4o` / `gpt-4o-mini`):** Ambiguity detection, search plan drafting, tool calling (`search_jobs` + remote fallback), per-posting relevance & employer-type classification (`direct_employer` vs. `staffing_agency`), skill extraction + top-35 alias clustering, and narrative brief synthesis via Pydantic structured output.
- **Deterministic Python:** Deduplication (ID, URL, and `(company, title, location)` fingerprint), `salary_is_predicted` filtering, hourly/daily/monthly-to-annual pay normalization, median & P25–P75 percentiles, IQR dispersion flagging, employer mix & frequency counts, posting-level `evidence_index`, recency buckets, skill canonicalization, confidence tag assignment, and a post-synthesis grounding verifier (`verify_brief`).

Every number in the final JSON and Markdown brief traces directly back to fetched postings.

## Graph Architecture

```mermaid
flowchart TD
    START([START]) --> intake_and_assess
    intake_and_assess -.->|ambiguous| clarify_with_user["clarify_with_user (HITL interrupt)"]
    intake_and_assess -.->|clear| plan_search
    clarify_with_user --> plan_search
    plan_search -.->|confirm enabled| confirm_plan["confirm_plan (optional HITL interrupt)"]
    plan_search -.->|direct| fetch_agent
    confirm_plan --> fetch_agent
    fetch_agent -.->|tool_calls| tools["ToolNode: search_jobs (Adzuna) / search_remote_jobs (Remotive fallback)"]
    tools --> fetch_agent
    fetch_agent -.->|done fetching| dedupe_and_filter
    dedupe_and_filter -.->|"< 15 postings & retry < 2"| broaden_search
    broaden_search --> fetch_agent
    dedupe_and_filter -.->|"enough postings or retries used"| analyze_batch["analyze_batch (parallel Send fan-out)"]
    dedupe_and_filter -.->|"0 postings after retries"| aggregate_metrics
    analyze_batch --> aggregate_metrics["aggregate_metrics (Python reducer + skill merge)"]
    aggregate_metrics --> write_brief["write_brief (Pydantic MarketBrief)"]
    write_brief --> verify_brief["verify_brief (deterministic grounding check)"]
    verify_brief -.->|"mismatch (retry <= 1)"| write_brief
    verify_brief -.->|verified| END([END])
```

### Typed State (`src/state.py`)
| Field Group | Fields | Purpose |
| --- | --- | --- |
| **Input & Memory** | `raw_request`, `user_id`, `preferred_currency`, `require_plan_confirmation` | Raw request, `InMemoryStore` key, currency preference, optional 2nd HITL gate |
| **HITL Clarification** | `is_clear`, `clarifying_questions`, `clarification_answers`, `clarification_done`, `parsed_request` | Ambiguity flags, 1–3 questions, resume payload, single-ask guard, parsed role/location/country |
| **Search & Retrieval** | `search_plan`, `plan_confirmed`, `messages`, `retry_count`, `broadening_history`, `raw_postings`, `deduped_postings`, `api_warnings`, `assumptions` | Query plan, `ToolNode` conversation, bounded broadening (`<= 2`), accumulated & deduped postings, audit warnings |
| **Map-Reduce Analysis** | `batch_extractions`, `aggregated_metrics` | `operator.add` reducer collecting parallel `Send` batches + deterministic metrics & `evidence_index` |
| **Outputs & Guardrail** | `market_brief_json`, `market_brief_md`, `brief_retry_count`, `verification_errors` | Validated `MarketBrief` dict, rendered Markdown, and deterministic `verify_brief` retry tracking |

### Confidence Thresholds & Salary Rules
| Confidence | Demand & Skills Criteria | Compensation Criteria |
| --- | --- | --- |
| **High** | `>= 30` relevant postings and `0` broadening retries | `>= 30` relevant postings, `>= 15` disclosed non-predicted salaries, `0` retries |
| **Medium** | `10–29` relevant postings or `1` broadening retry | `10–29` relevant postings and `>= 5` disclosed salaries (or `1` retry) |
| **Low** | `< 10` relevant postings or `2` retries exhausted | `< 5` disclosed salaries, `< 10` postings, or `2` retries exhausted |

- **Adzuna `salary_is_predicted` filtering:** Postings with `salary_is_predicted == "1"` are excluded from disclosed salary bands and pay-disclosure percentage (and logged in `run_notes`).
- **Minimum sample for pay band:** If `< 3` postings disclose real salaries, the brief reports `"Insufficient disclosed salary data"`.

## Project Structure

```text
.
├── app.py                   # Streamlit UI (HITL interrupt/resume + InMemoryStore + downloads)
├── cli.py                   # Interactive CLI runner
├── requirements.txt
├── .env.example
├── src/
│   ├── config.py            # Thresholds, FX rates, skill synonym map
│   ├── llm.py               # OpenAI models + retry/fallback structured output wrapper
│   ├── schemas.py           # Pydantic v2 models
│   ├── state.py             # AgentState TypedDict
│   ├── graph.py             # StateGraph, MemorySaver, InMemoryStore, Send fan-out
│   ├── tools/
│   │   ├── adzuna.py        # @tool search_jobs with tenacity backoff & Command state updates
│   │   └── fallback_jobs.py # @tool search_remote_jobs (zero-key Remotive fallback)
│   └── nodes/
│       ├── intake.py        # Ambiguity detection + Store lookup
│       ├── clarify.py       # Pure interrupt() node (zero LLM calls)
│       ├── planner.py       # SearchPlan, optional confirm_plan(), broaden_search()
│       ├── fetcher.py       # Tool-calling fetch_agent + deterministic deduplication
│       ├── analyzer.py      # Send batch map node + skill merge + deterministic Python reducer
│       └── writer.py        # MarketBrief structured output + verify_brief guardrail + Markdown
├── samples/                 # Clear & ambiguous sample run artifacts
├── tests/test_edge_cases.py # Edge-case unit & graph integration tests
└── WRITEUP.md               # 1-page architecture & reflection note
```

## Setup & Running

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Fill in `GEMINI_API_KEY` (free key at [aistudio.google.com](https://aistudio.google.com/)), `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` (free keys at [developer.adzuna.com](https://developer.adzuna.com/)). Or set `OPENAI_API_KEY` to use OpenAI.

3. **Run the interactive CLI:**
   ```bash
   python cli.py "Data Analyst, Bangalore" --output-dir samples/clear_run
   python cli.py "Engineer, Texas" --output-dir samples/ambiguous_run
   ```
   Add `--confirm-plan` to enable the optional second HITL pause before fetching.

4. **Run the Streamlit Web UI:**
   ```bash
   streamlit run app.py
   ```

5. **Run the automated test suite:**
   ```bash
   pytest -v
   ```

## Known Limitations
- **Snippet truncation:** Adzuna search responses return truncated description snippets (~500 chars), so niche or deeply buried skills may be undercounted compared to full ATS job pages.
- **Pay disclosure bias:** Employers that disclose salaries often skew toward regulated bands or higher-paying competitive roles; Adzuna-predicted salaries are excluded to preserve auditability.
- **Staffing agency reposts:** Content fingerprinting collapses exact `(company, title, location)` duplicates, but multiple staffing agencies advertising the same unnamed end-client role remain distinct.
- **Static FX & heuristics:** Cross-currency conversions use reference FX rates in `src/config.py`, and period normalization (hourly/monthly vs annual) relies on keyword and numeric heuristics documented in `run_notes`.
