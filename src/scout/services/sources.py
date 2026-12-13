"""Common JobSource interface, shared search result, and source fallback."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from scout.schemas import HiringRequest, JobPosting


@dataclass(frozen=True)
class SourceSearchResult:
    """Normalized search result returned by any JobSource implementation."""

    source: str
    postings: list[JobPosting]
    total_matches: int | None
    from_cache: bool
    pages_fetched: int
    api_calls_used: int
    cache_hits: int
    skipped_malformed: int = 0
    warnings: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)

    @property
    def total_count(self) -> int | None:
        return self.total_matches


@runtime_checkable
class JobSource(Protocol):
    """Common interface implemented by job board adapters."""

    @property
    def source_name(self) -> str: ...

    def search_request(
        self,
        request: HiringRequest,
        *,
        distance: int | None = None,
        max_days_old: int | None = None,
        max_pages: int | None = None,
    ) -> SourceSearchResult: ...


@dataclass(frozen=True)
class SourceSkip:
    """Record explaining why a job source was skipped during fallback."""

    source: str
    reason: str


@dataclass(frozen=True)
class FallbackFetchResult:
    """Outcome of trying job sources in configured priority order."""

    result: SourceSearchResult | None
    skipped: list[SourceSkip] = field(default_factory=list)


def fetch_with_fallback(
    request: HiringRequest,
    sources: Mapping[str, JobSource],
    source_order: Sequence[str],
    *,
    distance: int | None = None,
    max_days_old: int | None = None,
    max_pages: int | None = None,
) -> FallbackFetchResult:
    """Try configured sources in order until one yields postings."""
    skipped: list[SourceSkip] = []

    for name in source_order:
        source = sources.get(name)
        if source is None:
            skipped.append(SourceSkip(source=name, reason="source not configured"))
            continue

        try:
            result = source.search_request(
                request,
                distance=distance,
                max_days_old=max_days_old,
                max_pages=max_pages,
            )
        except Exception as exc:
            skipped.append(
                SourceSkip(source=name, reason=f"{type(exc).__name__}: {exc}")
            )
            continue

        if not result.postings:
            skipped.append(SourceSkip(source=name, reason="returned 0 postings"))
            continue

        return FallbackFetchResult(result=result, skipped=skipped)

    return FallbackFetchResult(result=None, skipped=skipped)
