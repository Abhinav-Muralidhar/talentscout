"""Pydantic data models for requests, job postings, and LLM/graph outputs."""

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
    """Relevance decision for a single posting title."""

    model_config = ConfigDict(str_strip_whitespace=True)

    source: str = Field(min_length=1)
    id: str = Field(min_length=1)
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
