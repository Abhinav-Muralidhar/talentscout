"""Deterministic job posting deduplication and cross-source field merging."""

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


def _has_salary(posting: JobPosting) -> bool:
    return posting.salary_min is not None or posting.salary_max is not None


def _merge_duplicate_posting(
    existing: JobPosting,
    incoming: JobPosting,
) -> JobPosting:
    """Merge a cross-source duplicate, keeping the longer description and salary."""
    updates: dict[str, object] = {}

    if len(incoming.description.strip()) > len(existing.description.strip()):
        updates["description"] = incoming.description

    take_incoming_salary = (
        not _has_salary(existing) and _has_salary(incoming)
    ) or (
        _has_salary(incoming)
        and existing.salary_is_predicted
        and not incoming.salary_is_predicted
    )
    if take_incoming_salary:
        updates.update(
            {
                "salary_min": incoming.salary_min,
                "salary_max": incoming.salary_max,
                "salary_period": incoming.salary_period,
                "currency": incoming.currency,
                "salary_is_predicted": incoming.salary_is_predicted,
                "salary_period_inferred": incoming.salary_period_inferred,
                "currency_inferred": incoming.currency_inferred,
            }
        )

    if not existing.company and incoming.company:
        updates["company"] = incoming.company
    if not existing.url and incoming.url:
        updates["url"] = incoming.url
    if not existing.created_at and incoming.created_at:
        updates["created_at"] = incoming.created_at

    return existing.model_copy(update=updates) if updates else existing


def dedupe_postings(postings: Sequence[JobPosting]) -> list[JobPosting]:
    """Deduplicate by (source, id), then merge cross-source (title, company, location) matches."""
    seen_source_ids: set[tuple[str, str]] = set()
    composite_index: dict[tuple[str, str, str], int] = {}
    unique: list[JobPosting] = []

    for posting in postings:
        source_id = (posting.source, posting.id)
        if source_id in seen_source_ids:
            continue
        seen_source_ids.add(source_id)

        composite = _composite_key(posting)
        existing_idx = composite_index.get(composite)
        if existing_idx is not None:
            unique[existing_idx] = _merge_duplicate_posting(
                unique[existing_idx],
                posting,
            )
            continue

        composite_index[composite] = len(unique)
        unique.append(posting)

    return unique
