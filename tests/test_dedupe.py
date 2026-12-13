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
