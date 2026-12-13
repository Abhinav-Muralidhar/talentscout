"""JSearch (/search-v2) API client, credit tracking, and response adapter."""

from collections.abc import Callable, Mapping
import time
from typing import Any

import httpx

from scout.config import (
    JSEARCH_ALLOWED_DATE_POSTED,
    JSEARCH_BASE_URL,
    JSEARCH_SEARCH_ENDPOINT,
    ScoutConfig,
)
from scout.schemas import HiringRequest, JobPosting
from scout.services.cache import FileCache, build_cache_key
from scout.services.http_utils import (
    execute_get_json,
    install_http_log_redaction,
    parse_positive_salary,
)
from scout.services.sources import SourceSearchResult
from scout.services.usage import SourceQuota, UsageLedger, UsageLimitError


class JSearchError(Exception):
    """Base error for JSearch API failures."""


class JSearchAuthError(JSearchError):
    """Raised on authentication/authorization failures (401/403)."""


class JSearchRateLimitError(JSearchError):
    """Raised when rate-limiting (429) persists across retries."""


class JSearchServerError(JSearchError):
    """Raised when 5xx errors persist across retries."""


class JSearchTimeoutError(JSearchError):
    """Raised when a JSearch HTTP request times out."""


class JSearchCreditCapError(JSearchError, UsageLimitError):
    """Raised when per-run or monthly JSearch credit limits are reached."""


class JSearchRequestError(JSearchError):
    """Raised for invalid inputs, non-retryable 4xx, or malformed payloads."""


def map_max_days_old_to_date_posted(max_days_old: int) -> tuple[str, str | None]:
    """Map max_days_old to JSearch date_posted, warning when bucket is wider."""
    if max_days_old < 1:
        raise JSearchRequestError("JSearch max_days_old must be >= 1.")
    if max_days_old == 1:
        return "today", None
    if max_days_old <= 3:
        warning = (
            None
            if max_days_old == 3
            else f"Requested max_days_old={max_days_old} mapped to wider JSearch date_posted='3days' bucket (up to 3 days)."
        )
        return "3days", warning
    if max_days_old <= 7:
        warning = (
            None
            if max_days_old == 7
            else f"Requested max_days_old={max_days_old} mapped to wider JSearch date_posted='week' bucket (up to 7 days)."
        )
        return "week", warning
    if max_days_old <= 30:
        warning = (
            None
            if max_days_old == 30
            else f"Requested max_days_old={max_days_old} mapped to wider JSearch date_posted='month' bucket (up to 30 days)."
        )
        return "month", warning
    return (
        "all",
        f"Requested max_days_old={max_days_old} mapped to unbounded JSearch date_posted='all' bucket.",
    )


def validate_jsearch_payload(payload: Mapping[str, Any]) -> None:
    """Validate that a JSearch /search-v2 response has data.jobs and optional cursor."""
    data = payload.get("data")
    if not isinstance(data, Mapping):
        raise JSearchRequestError(
            "Unrecognised JSearch response shape: 'data' must be an object."
        )
    jobs = data.get("jobs")
    if not isinstance(jobs, list):
        raise JSearchRequestError(
            "Unrecognised JSearch response shape: missing 'data.jobs' list."
        )
    cursor = data.get("cursor")
    if cursor is not None and not isinstance(cursor, str):
        raise JSearchRequestError(
            "Unrecognised JSearch response shape: 'data.cursor' must be a string."
        )


def _build_search_location(raw: Mapping[str, Any]) -> str:
    direct = raw.get("job_location")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    parts = [
        str(raw.get(field)).strip()
        for field in ("job_city", "job_state", "job_country")
        if isinstance(raw.get(field), str) and str(raw.get(field)).strip()
    ]
    return ", ".join(parts) if parts else "Unknown"


def _extract_cursor(payload: Mapping[str, Any]) -> str | None:
    data = payload["data"]
    cursor = data.get("cursor")
    if isinstance(cursor, str) and cursor.strip():
        return cursor.strip()
    return None


def _extract_total_matches(payload: Mapping[str, Any]) -> int | None:
    for container in (payload, payload.get("data")):
        if not isinstance(container, Mapping):
            continue
        for key in ("total_matches", "total", "total_jobs", "count"):
            value = container.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                return value
    return None


def adapt_jsearch_job(raw: Mapping[str, Any]) -> JobPosting:
    """Convert one JSearch /search-v2 job item without assuming currency."""
    job_id = str(raw.get("job_id") or "").strip()
    title = str(raw.get("job_title") or "").strip()
    if not job_id or not title:
        raise JSearchRequestError(
            "JSearch job payload is missing required 'job_id' or 'job_title'."
        )

    employer = raw.get("employer_name")
    company = str(employer).strip() if isinstance(employer, str) and employer.strip() else None
    location = _build_search_location(raw)
    description = str(raw.get("job_description") or "")
    url = str(raw.get("job_apply_link") or "")
    created_at = str(
        raw.get("job_posted_at_datetime_utc") or raw.get("job_posted_at") or ""
    )

    salary_min = parse_positive_salary(raw.get("job_min_salary"))
    salary_max = parse_positive_salary(raw.get("job_max_salary"))
    raw_period = raw.get("job_salary_period")
    salary_period = (
        raw_period.strip().lower()
        if isinstance(raw_period, str) and raw_period.strip()
        else None
    )

    return JobPosting(
        id=job_id,
        source="jsearch",
        title=title,
        company=company,
        location=location,
        description=description,
        url=url,
        created_at=created_at,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_period=salary_period,
        currency=None,
        salary_is_predicted=False,
        salary_period_inferred=False,
        currency_inferred=False,
    )


class JSearchClient:
    """HTTP client for OpenWeb Ninja JSearch /search-v2 implementing JobSource."""

    def __init__(
        self,
        api_key: str,
        config: ScoutConfig | None = None,
        cache: FileCache | None = None,
        usage_ledger: UsageLedger | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key.strip():
            raise JSearchAuthError("JSearch API key must be non-empty.")

        self._api_key = api_key.strip()
        self._secrets = (self._api_key,)
        self._config = config or ScoutConfig()
        self._cache = cache
        self._usage_ledger = usage_ledger
        self._sleep_fn = sleep_fn
        self._credits_used = 0
        self._cache_hits = 0

        install_http_log_redaction(self._secrets)
        self._http = httpx.Client(
            timeout=httpx.Timeout(self._config.request_timeout_seconds),
            transport=transport,
        )

    @property
    def source_name(self) -> str:
        return "jsearch"

    @property
    def credits_used(self) -> int:
        return self._credits_used

    @property
    def cache_hits(self) -> int:
        return self._cache_hits

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "JSearchClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _endpoint_url(self, endpoint: str = JSEARCH_SEARCH_ENDPOINT) -> str:
        if endpoint != JSEARCH_SEARCH_ENDPOINT:
            raise ValueError(
                f"Disallowed JSearch endpoint {endpoint!r}; only {JSEARCH_SEARCH_ENDPOINT} is allowed."
            )
        return f"{JSEARCH_BASE_URL}{endpoint}"

    def _validate_country(self, country: str) -> str:
        normalized = country.strip().lower()
        if len(normalized) != 2 or not normalized.isalpha():
            raise JSearchRequestError(
                f"JSearch requires an explicit 2-letter country code, got {country!r}."
            )
        return normalized

    def _status_exception(self, response: httpx.Response, endpoint: str) -> Exception:
        status = response.status_code
        if status in (401, 403):
            return JSearchAuthError(
                f"JSearch authentication failed with status {status} on {endpoint}."
            )
        if status == 429:
            return JSearchRateLimitError(
                f"JSearch rate limit exceeded (429) on {endpoint}."
            )
        if 500 <= status < 600:
            return JSearchServerError(
                f"JSearch server error ({status}) on {endpoint}."
            )
        return JSearchRequestError(
            f"JSearch request failed with status {status} on {endpoint}."
        )

    def _consume_credit_budget(self) -> None:
        if self._credits_used >= self._config.jsearch_max_credits_per_run:
            raise JSearchCreditCapError(
                f"Reached JSearch per-run credit cap ({self._config.jsearch_max_credits_per_run})."
            )
        if self._usage_ledger is not None:
            quota = SourceQuota(
                monthly_limit=self._config.jsearch_monthly_limit,
            )
            try:
                self._usage_ledger.check_and_record("jsearch", quota, units=1)
            except UsageLimitError as exc:
                raise JSearchCreditCapError(str(exc)) from None
        self._credits_used += 1

    def fetch_page_raw(
        self,
        *,
        query: str,
        country: str,
        cursor: str | None = None,
        work_from_home: bool | None = None,
        date_posted: str | None = None,
    ) -> dict[str, Any]:
        """Fetch one /search-v2 page using header auth, cache, and credit cap."""
        clean_query = query.strip()
        if not clean_query:
            raise JSearchRequestError("JSearch query must be non-empty.")
        normalized_country = self._validate_country(country)

        if date_posted is not None and date_posted not in JSEARCH_ALLOWED_DATE_POSTED:
            raise JSearchRequestError(
                f"Unsupported JSearch date_posted {date_posted!r}."
            )

        endpoint = self._endpoint_url(JSEARCH_SEARCH_ENDPOINT)
        query_params: dict[str, Any] = {
            "query": clean_query,
            "country": normalized_country,
        }
        if cursor is not None and cursor.strip():
            query_params["cursor"] = cursor.strip()
        if work_from_home is not None:
            query_params["work_from_home"] = "true" if work_from_home else "false"
        if date_posted is not None:
            query_params["date_posted"] = date_posted

        cache_key = build_cache_key(endpoint, query_params)
        if self._cache is not None:
            cached = self._cache.get(cache_key)
            if cached is not None:
                validate_jsearch_payload(cached)
                self._cache_hits += 1
                return cached

        payload = execute_get_json(
            http_client=self._http,
            endpoint=endpoint,
            params=query_params,
            headers={"x-api-key": self._api_key},
            secrets=self._secrets,
            max_retries=self._config.max_retries,
            max_timeout_retries=self._config.max_timeout_retries,
            backoff_base_seconds=self._config.backoff_base_seconds,
            backoff_max_seconds=self._config.backoff_max_seconds,
            sleep_fn=self._sleep_fn,
            before_attempt=self._consume_credit_budget,
            on_timeout=lambda detail: JSearchTimeoutError(
                f"JSearch request timed out on {endpoint}: {detail}"
            ),
            on_transport_error=lambda detail: JSearchRequestError(
                f"JSearch transport error on {endpoint}: {detail}"
            ),
            on_invalid_json=lambda msg: JSearchRequestError(msg),
            on_status_error=self._status_exception,
            validate_payload=validate_jsearch_payload,
        )
        if self._cache is not None:
            self._cache.set(cache_key, payload)
        return payload

    def search(
        self,
        *,
        query: str,
        country: str,
        cursor: str | None = None,
        work_from_home: bool | None = None,
        date_posted: str | None = None,
        max_days_old: int | None = None,
        max_pages: int | None = None,
    ) -> SourceSearchResult:
        """Paginate via data.cursor on /search-v2 and adapt data.jobs into JobPostings."""
        if date_posted is not None and max_days_old is not None:
            raise JSearchRequestError(
                "Pass either date_posted or max_days_old, not both."
            )

        warnings: list[str] = []
        effective_date_posted = date_posted
        if max_days_old is not None:
            effective_date_posted, bucket_warning = map_max_days_old_to_date_posted(
                max_days_old
            )
            if bucket_warning:
                warnings.append(bucket_warning)

        page_limit = max_pages or self._config.max_pages_per_query
        credits_before = self._credits_used
        hits_before = self._cache_hits

        postings: list[JobPosting] = []
        total_matches: int | None = None
        pages_fetched = 0
        skipped_malformed = 0
        current_cursor = cursor
        seen_cursors: set[str] = set()

        for page_index in range(1, page_limit + 1):
            try:
                payload = self.fetch_page_raw(
                    query=query,
                    country=country,
                    cursor=current_cursor,
                    work_from_home=work_from_home,
                    date_posted=effective_date_posted,
                )

                if total_matches is None:
                    total_matches = _extract_total_matches(payload)

                raw_items = payload["data"]["jobs"]
                if not raw_items:
                    pages_fetched += 1
                    break

                page_postings: list[JobPosting] = []
                page_skipped = 0
                for raw_job in raw_items:
                    if not isinstance(raw_job, Mapping):
                        page_skipped += 1
                        continue
                    try:
                        page_postings.append(adapt_jsearch_job(raw_job))
                    except (JSearchRequestError, ValueError):
                        page_skipped += 1

                if not page_postings:
                    raise JSearchRequestError(
                        f"All {page_skipped} items on JSearch page {page_index} were malformed."
                    )

                postings.extend(page_postings)
                skipped_malformed += page_skipped
                pages_fetched += 1

                next_cursor = _extract_cursor(payload)
                if not next_cursor or next_cursor in seen_cursors:
                    break
                seen_cursors.add(next_cursor)
                current_cursor = next_cursor
            except JSearchError as exc:
                if pages_fetched == 0:
                    raise
                warnings.append(
                    f"Stopped JSearch pagination on page {page_index} ({type(exc).__name__}: {exc}); returning {len(postings)} earlier postings."
                )
                break

        if skipped_malformed > 0:
            warnings.append(f"Skipped {skipped_malformed} malformed JSearch job(s).")

        credits_delta = self._credits_used - credits_before
        hits_delta = self._cache_hits - hits_before
        return SourceSearchResult(
            source=self.source_name,
            postings=postings,
            total_matches=total_matches,
            from_cache=(credits_delta == 0 and hits_delta > 0),
            pages_fetched=pages_fetched,
            api_calls_used=credits_delta,
            cache_hits=hits_delta,
            skipped_malformed=skipped_malformed,
            warnings=warnings,
            assumptions=[],
        )

    def search_request(
        self,
        request: HiringRequest,
        *,
        distance: int | None = None,
        max_days_old: int | None = None,
        max_pages: int | None = None,
    ) -> SourceSearchResult:
        """Execute a HiringRequest via the common JobSource interface."""
        work_mode = (request.work_mode or "").strip().lower()
        work_from_home = True if work_mode == "remote" else None
        query = f"{request.role} in {request.location}"
        return self.search(
            query=query,
            country=request.country,
            work_from_home=work_from_home,
            max_days_old=max_days_old,
            max_pages=max_pages,
        )
