"""Pydantic data models for requests and normalized job postings."""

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
