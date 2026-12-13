"""Tests for two-stage job posting deduplication."""

from scout.domain.dedupe import dedupe_postings
from scout.schemas import JobPosting


def _make_posting(
    job_id: str,
    *,
    title: str = "Data Analyst",
    company: str | None = "Acme Corp",
    location: str = "Bengaluru",
) -> JobPosting:
    return JobPosting(
        id=job_id,
        title=title,
        company=company,
        location=location,
        url=f"https://example.com/{job_id}",
        created_at="2026-12-01T00:00:00Z",
    )


def test_dedupe_by_id_then_composite_key() -> None:
    postings = [
        _make_posting("1", title="Data Analyst", company="Acme Corp", location="Bengaluru"),
        _make_posting("1", title="Data Analyst Updated", company="Acme Corp", location="Bengaluru"),
        _make_posting("2", title="  data   analyst ", company="acme corp", location="BENGALURU"),
        _make_posting("3", title="Senior Data Analyst", company="Acme Corp", location="Bengaluru"),
        _make_posting("4", title="Data Analyst", company=None, location="Bengaluru"),
        _make_posting("5", title="Data Analyst", company=None, location="Bengaluru"),
        _make_posting("6", title="Data Analyst", company=None, location="Mumbai"),
    ]

    result = dedupe_postings(postings)
    assert [posting.id for posting in result] == ["1", "3", "4", "6"]
