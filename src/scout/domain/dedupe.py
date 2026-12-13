"""Deterministic job posting deduplication."""

from collections.abc import Sequence

from scout.schemas import JobPosting


def normalize_text(value: str | None) -> str:
    """Normalize text for composite deduplication comparisons."""
    if not value:
        return ""
    return " ".join(value.split()).lower()


def _composite_key(posting: JobPosting) -> tuple[str, str, str]:
    return (
        normalize_text(posting.title),
        normalize_text(posting.company),
        normalize_text(posting.location),
    )


def dedupe_postings(postings: Sequence[JobPosting]) -> list[JobPosting]:
    """Deduplicate postings first by ID, then by (title, company, location)."""
    seen_ids: set[str] = set()
    seen_composites: set[tuple[str, str, str]] = set()
    unique: list[JobPosting] = []

    for posting in postings:
        if posting.id in seen_ids:
            continue
        composite = _composite_key(posting)
        if composite in seen_composites:
            continue
        seen_ids.add(posting.id)
        seen_composites.add(composite)
        unique.append(posting)

    return unique
