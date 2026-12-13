"""Pydantic v2 structured output schemas for all LLM nodes."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class IntakeAssessment(BaseModel):
    """Structured ambiguity assessment and initial parsing of the hiring request."""

    is_clear: bool = Field(
        description=(
            "True if both the target role/discipline and geographic scope are specific enough "
            "to run a targeted job search; False if critically ambiguous (e.g., generic 'Engineer' "
            "without discipline or broad state/country like 'Texas' without city vs statewide clarity)."
        )
    )
    clarity_reason: str = Field(
        description="Short explanation of why the request is clear or what ambiguity exists."
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions with concrete options if is_clear is False; empty if True.",
    )
    role: str = Field(description="Normalized role title or best interpretation so far.")
    location: str = Field(description="Geographic location string (city, state, or country).")
    country_code: str = Field(
        description=(
            "2-letter lowercase ISO country code for Adzuna (e.g., 'us', 'in', 'gb', 'ca', 'au', 'de', 'sg') "
            "or 'unsupported' if the country is not supported by Adzuna."
        )
    )
    seniority: str | None = Field(
        default=None,
        description="Seniority level if specified (e.g., Junior, Mid, Senior, Staff), else None.",
    )
    work_mode: Literal["remote", "hybrid", "onsite", "unspecified"] = Field(
        default="unspecified",
        description="Work arrangement if mentioned in the request.",
    )
    currency: str | None = Field(
        default=None,
        description="3-letter ISO currency code if explicitly requested (e.g., USD, INR, GBP), else None.",
    )


class SearchPlan(BaseModel):
    """Structured query plan for fetching job postings from Adzuna."""

    country_code: str = Field(description="2-letter lowercase Adzuna country code (e.g., 'in', 'us', 'gb').")
    title_variants: list[str] = Field(
        min_length=1,
        max_length=3,
        description="1 to 3 realistic job title search strings (e.g., ['Data Analyst', 'Business Data Analyst']).",
    )
    location: str = Field(
        default="",
        description="Location string for Adzuna 'where' filter (e.g., 'Bangalore', 'Austin, Texas', or '' for nationwide).",
    )
    max_days_old: int = Field(
        default=30,
        ge=7,
        le=120,
        description="Recency window in days for Adzuna max_days_old filter.",
    )
    target_postings: int = Field(
        default=100,
        ge=25,
        le=250,
        description="Target number of postings to retrieve across pages.",
    )
    rationale: str = Field(
        description="Brief explanation of why these query variants and location settings were chosen."
    )


class PostingExtraction(BaseModel):
    """Relevance judgment, employer type, and deduplicated skill tags for a single job posting."""

    posting_id: str = Field(description="Exact posting ID from the input batch.")
    is_relevant: bool = Field(
        description="True if the posting genuinely matches the target role/discipline; False if off-target."
    )
    relevance_reason: str = Field(
        description="Very brief reason (max 12 words) for relevance decision."
    )
    employer_type: Literal["direct_employer", "staffing_agency", "unknown"] = Field(
        default="unknown",
        description=(
            "Classify whether the posting company is a direct hiring employer or a third-party "
            "staffing/recruiting agency."
        ),
    )
    skills: list[str] = Field(
        default_factory=list,
        description=(
            "Deduplicated list of hard/technical/domain skills explicitly requested in this posting. "
            "Use canonical names like 'SQL', 'Python', 'PostgreSQL', 'Power BI', 'AWS', 'Kubernetes'."
        ),
    )


class BatchExtractionResult(BaseModel):
    """Structured extraction output for one batch of job postings."""

    extractions: list[PostingExtraction] = Field(default_factory=list)


class SkillAliasPair(BaseModel):
    """Maps a variant skill string onto a single canonical cluster name."""

    raw_skill: str
    canonical_skill: str


class SkillMergeMap(BaseModel):
    """LLM-assisted normalization pass over top unique skill strings."""

    mappings: list[SkillAliasPair] = Field(default_factory=list)


class InsightItem(BaseModel):
    """A single evidence-backed finding in the market brief."""

    category: Literal["Demand & Volume", "Compensation", "Skills", "Competition & Geography"]
    finding: str = Field(description="Concise, specific finding quoting exact verified figures from metrics.")
    confidence: Literal["High", "Medium", "Low"]
    evidence_count: int = Field(
        ge=0,
        description="Number of relevant or disclosed-salary postings supporting this finding.",
    )


class RecommendationBlock(BaseModel):
    """Actionable hiring recommendations for the CSM to share with the client."""

    suggested_title: str = Field(description="Recommended job title to maximize qualified applicant reach.")
    salary_band: str = Field(
        description="Recommended compensation band grounded in observed P25-P75 / median, or explicit insufficient-data note."
    )
    top_skills: list[str] = Field(
        default_factory=list,
        description="Top skills to lead the job description with, ordered by posting frequency.",
    )
    ad_strategy_note: str = Field(
        description="One practical recruiting/campaign note for the client (e.g., pay transparency, location reach)."
    )


class HiringOutlook(BaseModel):
    """Overall market difficulty assessment."""

    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(description="One-line justification grounded in posting volume, employer competition, and pay data.")


class RunNotes(BaseModel):
    """Audit trail of clarifications, sample size, broadening, and caveats."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_fetched: int = Field(ge=0)
    postings_deduped: int = Field(ge=0)
    postings_relevant: int = Field(ge=0)
    broadening_steps: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    currency_and_salary_notes: str
    api_warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured talent market brief handed by a CSM to a client."""

    role: str
    location: str
    country_code: str
    currency: str
    summary: str = Field(description="2-3 sentences summarizing the hiring market for this role and location.")
    insights: list[InsightItem] = Field(min_length=3)
    recommendations: RecommendationBlock
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
