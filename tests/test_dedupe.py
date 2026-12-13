"""Tests for two-stage job posting deduplication."""

from scout.domain.dedupe import dedupe_postings
from scout.schemas import JobPosting


def _make_posting(
    job_id: str,
    *,
    source: str = "adzuna",
    title: str = "Data Analyst",
    company: str | None = "Acme Corp",
    location: str = "Bengaluru",
) -> JobPosting:
    return JobPosting(
        id=job_id,
        source=source,
        title=title,
        company=company,
        location=location,
        url=f"https://example.com/{job_id}",
        created_at="2026-12-01T00:00:00Z",
    )


def test_dedupe_by_source_and_id_then_composite_key() -> None:
    postings = [
        _make_posting("1", source="adzuna", title="Data Analyst", company="Acme Corp", location="Bengaluru"),
        _make_posting("1", source="adzuna", title="Data Analyst Updated", company="Acme Corp", location="Bengaluru"),
        _make_posting("1", source="jsearch", title="BI Engineer", company="Beta Ltd", location="Mumbai"),
        _make_posting("2", source="adzuna", title="  data   analyst ", company="acme corp", location="BENGALURU"),
        _make_posting("3", source="adzuna", title="Senior Data Analyst", company="Acme Corp", location="Bengaluru"),
        _make_posting("4", source="adzuna", title="Data Analyst", company=None, location="Bengaluru"),
        _make_posting("5", source="adzuna", title="Data Analyst", company=None, location="Bengaluru"),
        _make_posting("6", source="adzuna", title="Data Analyst", company=None, location="Mumbai"),
    ]

    result = dedupe_postings(postings)
    assert [(p.source, p.id) for p in result] == [
        ("adzuna", "1"),
        ("jsearch", "1"),
        ("adzuna", "3"),
        ("adzuna", "4"),
        ("adzuna", "6"),
    ]


def test_cross_source_duplicate_keeps_longer_description_and_salary() -> None:
    adzuna_copy = JobPosting(
        id="az_1",
        source="adzuna",
        title="Data Analyst",
        company="Acme Corp",
        location="Bengaluru",
        description="Short 50-char snippet...",
        url="https://adzuna.in/1",
        created_at="2026-12-01T00:00:00Z",
        salary_min=800000,
        salary_max=1000000,
        salary_period="annual",
        currency="INR",
        salary_is_predicted=False,
    )
    jsearch_copy = JobPosting(
        id="js_1",
        source="jsearch",
        title="  data analyst ",
        company="acme corp",
        location="bengaluru",
        description="A" * 500,
        url="https://example.com/js1",
        created_at="2026-12-02T00:00:00Z",
        salary_min=None,
        salary_max=None,
    )

    merged_az_first = dedupe_postings([adzuna_copy, jsearch_copy])
    assert len(merged_az_first) == 1
    assert merged_az_first[0].description == "A" * 500
    assert merged_az_first[0].salary_min == 800000
    assert merged_az_first[0].salary_max == 1000000
    assert merged_az_first[0].currency == "INR"

    merged_js_first = dedupe_postings([jsearch_copy, adzuna_copy])
    assert len(merged_js_first) == 1
    assert merged_js_first[0].description == "A" * 500
    assert merged_js_first[0].salary_min == 800000
    assert merged_js_first[0].salary_max == 1000000
    assert merged_js_first[0].currency == "INR"
