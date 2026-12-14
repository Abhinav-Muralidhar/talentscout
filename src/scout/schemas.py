"""Pydantic data models for requests, postings, analysis, and MarketBrief."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def parse_salary_is_predicted(value: Any) -> bool:
    """Explicitly parse Adzuna's salary_is_predicted flag without bool(str)."""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value in (0, 1):
            return value == 1
        raise ValueError(f"Unsupported integer salary_is_predicted: {value!r}")
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("1", "true"):
            return True
        if normalized in ("0", "false", ""):
            return False
        raise ValueError(f"Unsupported string salary_is_predicted: {value!r}")
    raise ValueError(f"Unsupported type for salary_is_predicted: {type(value).__name__}")


class HiringRequest(BaseModel):
    """Normalized hiring request parameters."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: str = Field(min_length=1)
    country: str = Field(min_length=2, max_length=2)
    location: str = Field(min_length=1)
    location_scope: Literal["city", "state", "country"] | None = None
    seniority: str | None = None
    work_mode: str | None = None
    currency: str | None = None

    @field_validator("country")
    @classmethod
    def normalize_country(cls, value: str) -> str:
        return value.lower()


class JobPosting(BaseModel):
    """Normalized job posting from an external job board."""

    model_config = ConfigDict(str_strip_whitespace=True)

    id: str = Field(min_length=1)
    source: str = Field(default="adzuna", min_length=1)
    title: str = Field(min_length=1)
    company: str | None = None
    location: str = ""
    description: str = ""
    url: str = ""
    created_at: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    salary_period: str | None = None
    currency: str | None = None
    salary_is_predicted: bool = False
    salary_period_inferred: bool = False
    currency_inferred: bool = False

    @field_validator("salary_is_predicted", mode="before")
    @classmethod
    def validate_salary_is_predicted(cls, value: Any) -> bool:
        return parse_salary_is_predicted(value)


class AssessmentOutput(BaseModel):
    """Structured LLM assessment of the user's hiring request and answers."""

    model_config = ConfigDict(str_strip_whitespace=True)

    role: str | None = None
    country: str | None = None
    location: str | None = None
    location_scope: Literal["city", "state", "country"] | None = None
    seniority: str | None = None
    work_mode: str | None = None
    currency: str | None = None
    needs_clarification: bool = False
    questions: list[str] = Field(default_factory=list, max_length=3)
    assumptions: list[str] = Field(default_factory=list)


class SearchPlan(BaseModel):
    """Structured plan controlling search queries, location, date range, and target."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title_variants: list[str] = Field(min_length=1)
    country: str = Field(min_length=2, max_length=2)
    location: str = Field(min_length=1)
    distance: int | None = None
    max_days_old: int = Field(ge=1)
    target_count: int = Field(ge=1)
    stage: Literal["initial", "broaden_days_titles", "broaden_location"] = "initial"


class TitleRelevanceDecision(BaseModel):
    """Relevance decision for a single posting title keyed by per-batch key."""

    model_config = ConfigDict(str_strip_whitespace=True)

    key: str = Field(min_length=1)
    relevant: bool
    reason: str = ""


class TitleRelevanceBatch(BaseModel):
    """Batched LLM title relevance decisions."""

    decisions: list[TitleRelevanceDecision] = Field(default_factory=list)


class BroadenSuggestions(BaseModel):
    """Structured LLM suggestions for broadening search queries or location."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title_variants: list[str] = Field(default_factory=list)
    wider_location: str | None = None
    wider_location_scope: Literal["state", "country"] | None = None
    assumption: str = ""


class ClarificationTurn(BaseModel):
    """Paired questions asked in a clarification round and the user's answer."""

    round: int = Field(ge=1)
    questions: list[str] = Field(default_factory=list)
    answer: str = ""


class PostingSkills(BaseModel):
    """Skills extracted for a single job posting."""

    model_config = ConfigDict(str_strip_whitespace=True)

    source: str = Field(min_length=1)
    id: str = Field(min_length=1)
    skills: list[str] = Field(default_factory=list)


class ExtractedPostingSkills(BaseModel):
    """Structured LLM skill extraction item keyed by a short per-batch ID."""

    model_config = ConfigDict(str_strip_whitespace=True)

    key: str = Field(min_length=1)
    skills: list[str] = Field(default_factory=list)


class SkillBatchOutput(BaseModel):
    """Structured LLM output for a batch of posting skill extractions."""

    items: list[ExtractedPostingSkills] = Field(default_factory=list)


class SkillBatchResult(BaseModel):
    """Validated and normalized skill extraction result for one Send batch."""

    batch_index: int = Field(ge=0)
    posting_skills: list[PostingSkills] = Field(default_factory=list)
    missing_postings: list[str] = Field(default_factory=list)
    full_descriptions_analysed: int = Field(default=0, ge=0)
    truncated_count: int = Field(default=0, ge=0)
    model_used: str = ""


class SkillStat(BaseModel):
    """Aggregated posting frequency for a normalized skill."""

    skill: str
    posting_count: int = Field(ge=0)
    share_pct: float = Field(ge=0.0)


class EmployerStat(BaseModel):
    """Aggregated posting count for a single employer."""

    employer: str
    posting_count: int = Field(ge=0)


class RecencyStats(BaseModel):
    """Posting age breakdown relative to analysis timestamp."""

    stale_days: int = Field(default=21, ge=1)
    dated_count: int = Field(default=0, ge=0)
    last_24h: int = Field(default=0, ge=0)
    last_7d: int = Field(default=0, ge=0)
    within_stale_days: int = Field(default=0, ge=0)
    older_than_stale_days: int = Field(default=0, ge=0)
    unknown_date: int = Field(default=0, ge=0)
    older_than_stale_share: float = Field(default=0.0, ge=0.0)


class SalaryStats(BaseModel):
    """Annual single-currency salary distribution computed strictly in Python."""

    sample_size: int = Field(default=0, ge=0)
    disclosure_share_pct: float = Field(default=0.0, ge=0.0)
    currency: str | None = None
    requested_currency: str | None = None
    period: str = "annual"
    median: float | None = None
    p25: float | None = None
    p75: float | None = None
    methodology: str = (
        "Calculated from verified, positive, non-predicted annual postings in one currency "
        "using each posting's midpoint ((salary_min + salary_max) / 2, or the single "
        "provided bound when only min or max is present)."
    )
    excluded_predicted: int = Field(default=0, ge=0)
    excluded_non_positive: int = Field(default=0, ge=0)
    excluded_missing_currency: int = Field(default=0, ge=0)
    excluded_other_currency: int = Field(default=0, ge=0)
    excluded_non_annual: int = Field(default=0, ge=0)


class Recommendations(BaseModel):
    """Code-computed hiring recommendations derived from market metrics."""

    recommended_title: str
    title_rule: str
    salary_band: str | None = None
    salary_band_note: str = ""
    salary_confidence: Literal["High", "Medium", "Low"]
    top_skills: list[str] = Field(default_factory=list, max_length=5)


class NarrativeInsight(BaseModel):
    """Single narrative insight generated by the LLM citing a metric key."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1)
    metric_key: str = Field(min_length=1)


class NarrativeDraft(BaseModel):
    """Structured LLM output for MarketBrief narrative."""

    model_config = ConfigDict(str_strip_whitespace=True)

    outlook_reason: str = Field(min_length=1)
    executive_summary: str = Field(min_length=1)
    insights: list[NarrativeInsight] = Field(default_factory=list)


class GroundedInsight(BaseModel):
    """Validated insight enriched in Python with exact sample size and posting IDs."""

    text: str
    what_this_means: str = ""
    metric_key: str
    n: int = Field(ge=0)
    confidence: Literal["High", "Medium", "Low"]
    posting_ids: list[str] = Field(default_factory=list)


class RunNotes(BaseModel):
    """Auditability metadata included in every MarketBrief."""

    qa_history: list[ClarificationTurn] = Field(default_factory=list)
    postings_collected: int = Field(default=0, ge=0)
    postings_deduped: int = Field(default=0, ge=0)
    postings_analysed: int = Field(default=0, ge=0)
    full_descriptions_analysed: int = Field(default=0, ge=0)
    snippet_only_excluded: int = Field(default=0, ge=0)
    missing_skill_postings: int = Field(default=0, ge=0)
    missing_skill_posting_ids: list[str] = Field(default_factory=list)
    failed_skill_batches: int = Field(default=0, ge=0)
    truncated_descriptions: int = Field(default=0, ge=0)
    assumptions: list[str] = Field(default_factory=list)
    models_used: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured talent market brief persisted to JSON and Markdown."""

    request: HiringRequest | None = None
    total_matches: int | None = None
    relevant_count: int = Field(default=0, ge=0)
    sources_breakdown: dict[str, int] = Field(default_factory=dict)
    demand_confidence: Literal["High", "Medium", "Low"]
    skills_confidence: Literal["High", "Medium", "Low"]
    salary_confidence: Literal["High", "Medium", "Low"]
    outlook_rating: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_confidence: Literal["High", "Medium", "Low"]
    outlook_is_default: bool = False
    outlook_label: str
    outlook_proxy_disclaimer: str
    outlook_reason: str
    executive_summary: str
    top_skills: list[SkillStat] = Field(default_factory=list)
    per_posting_skills: list[PostingSkills] = Field(default_factory=list)
    top_employers: list[EmployerStat] = Field(default_factory=list)
    recency: RecencyStats
    salary: SalaryStats
    recommendations: Recommendations
    insights: list[GroundedInsight] = Field(default_factory=list)
    rejected_insight_keys: list[str] = Field(default_factory=list)
    run_notes: RunNotes
    generated_at: str
