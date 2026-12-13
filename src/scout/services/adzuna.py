"""Adzuna Jobs API client, credential-safe logging/errors, and response adapter."""

from collections.abc import Callable, Mapping, Sequence
import time
from typing import Any

import httpx

from scout.config import (
    ADZUNA_BASE_URL,
    ADZUNA_DEFAULT_SALARY_PERIOD,
    COUNTRY_CURRENCY,
    SUPPORTED_COUNTRIES,
    ScoutConfig,
)
from scout.schemas import HiringRequest, JobPosting, parse_salary_is_predicted
from scout.services.cache import FileCache, build_cache_key
from scout.services.http_utils import (
    execute_get_json,
    install_http_log_redaction,
    parse_positive_salary,
)
from scout.services.sources import SourceSearchResult
from scout.services.usage import SourceQuota, UsageLedger, UsageLimitError


class AdzunaError(Exception):
    """Base error for Adzuna API failures."""


class UnsupportedCountryError(AdzunaError):
    """Raised when a country code is not supported by Adzuna."""


class AdzunaAuthError(AdzunaError):
    """Raised on authentication/authorization failures (401/403)."""


class AdzunaRateLimitError(AdzunaError):
    """Raised when rate-limiting (429) persists across retries."""


class AdzunaServerError(AdzunaError):
    """Raised when 5xx errors persist across retries."""


class AdzunaTimeoutError(AdzunaError):
    """Raised when an Adzuna HTTP request times out."""


class AdzunaCallCapError(AdzunaError, UsageLimitError):
    """Raised when the configured HTTP call budget or quota is exhausted."""


class AdzunaRequestError(AdzunaError):
    """Raised for non-retryable client, transport, or payload errors."""


AdzunaSearchResult = SourceSearchResult


def _extract_display_name(raw_obj: Any) -> str | None:
    if isinstance(raw_obj, Mapping):
        name = raw_obj.get("display_name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return None


def validate_adzuna_payload(payload: Mapping[str, Any]) -> None:
    """Validate that an Adzuna response has the expected results list shape."""
    results = payload.get("results")
    if not isinstance(results, list):
        raise AdzunaRequestError(
            "Unrecognised Adzuna response shape: missing 'results' list."
        )
    raw_count = payload.get("count")
    if raw_count is not None and (
        not isinstance(raw_count, int) or isinstance(raw_count, bool)
    ):
        raise AdzunaRequestError(
            "Unrecognised Adzuna response shape: invalid 'count' value."
        )


def adapt_adzuna_job(
    raw: Mapping[str, Any],
    country: str,
    infer_salary_metadata: bool = True,
) -> JobPosting:
    """Convert a single raw Adzuna job JSON object into a JobPosting."""
    job_id = str(raw.get("id") or "").strip()
    title = str(raw.get("title") or "").strip()
    if not job_id or not title:
        raise AdzunaRequestError("Adzuna job payload is missing required 'id' or 'title'.")

    company = _extract_display_name(raw.get("company"))
    location = _extract_display_name(raw.get("location")) or "Unknown"
    description = str(raw.get("description") or "")
    url = str(raw.get("redirect_url") or "")
    created_at = str(raw.get("created") or "")

    salary_min = parse_positive_salary(raw.get("salary_min"))
    salary_max = parse_positive_salary(raw.get("salary_max"))
    salary_is_predicted = parse_salary_is_predicted(raw.get("salary_is_predicted"))

    salary_period: str | None = None
    salary_period_inferred = False
    currency: str | None = None
    currency_inferred = False

    has_salary = salary_min is not None or salary_max is not None
    if has_salary:
        raw_period = raw.get("salary_period")
        if isinstance(raw_period, str) and raw_period.strip():
            salary_period = raw_period.strip().lower()
        elif infer_salary_metadata:
            salary_period = ADZUNA_DEFAULT_SALARY_PERIOD
            salary_period_inferred = True

        raw_currency = raw.get("currency")
        if isinstance(raw_currency, str) and raw_currency.strip():
            currency = raw_currency.strip().upper()
        elif infer_salary_metadata:
            inferred_currency = COUNTRY_CURRENCY.get(country.lower())
            if inferred_currency:
                currency = inferred_currency
                currency_inferred = True

    return JobPosting(
        id=job_id,
        source="adzuna",
        title=title,
        company=company,
        location=location,
        description=description,
        url=url,
        created_at=created_at,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_period=salary_period,
        currency=currency,
        salary_is_predicted=salary_is_predicted,
        salary_period_inferred=salary_period_inferred,
        currency_inferred=currency_inferred,
    )


def _collect_inference_assumptions(
    postings: Sequence[JobPosting],
    country: str,
) -> list[str]:
    """Build deterministic assumption notes when salary metadata was inferred."""
    assumptions: list[str] = []
    if any(posting.salary_period_inferred for posting in postings):
        assumptions.append(
            f"Inferred salary_period='{ADZUNA_DEFAULT_SALARY_PERIOD}' from Adzuna API convention for postings with numeric salaries."
        )
    if any(posting.currency_inferred for posting in postings):
        currency = COUNTRY_CURRENCY.get(country.lower(), "unknown")
        assumptions.append(
            f"Inferred currency='{currency}' from country='{country.lower()}' for postings without explicit currency."
        )
    return assumptions


class AdzunaClient:
    """HTTP client for Adzuna job search implementing JobSource."""

    def __init__(
        self,
        app_id: str,
        app_key: str,
        config: ScoutConfig | None = None,
        cache: FileCache | None = None,
        usage_ledger: UsageLedger | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not app_id.strip() or not app_key.strip():
            raise AdzunaAuthError("Adzuna credentials must be non-empty.")

        self._app_id = app_id.strip()
        self._app_key = app_key.strip()
        self._secrets = (self._app_id, self._app_key)
        self._config = config or ScoutConfig()
        self._cache = cache
        self._usage_ledger = usage_ledger
        self._sleep_fn = sleep_fn
        self._api_calls_used = 0
        self._cache_hits = 0

        install_http_log_redaction(self._secrets)
        self._http = httpx.Client(
            timeout=httpx.Timeout(self._config.request_timeout_seconds),
            transport=transport,
        )

    @property
    def source_name(self) -> str:
        return "adzuna"

    @property
    def api_calls_used(self) -> int:
        return self._api_calls_used

    @property
    def cache_hits(self) -> int:
        return self._cache_hits

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "AdzunaClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _validate_country(self, country: str) -> str:
        normalized = country.strip().lower()
        if normalized not in SUPPORTED_COUNTRIES:
            raise UnsupportedCountryError(
                f"Country {country!r} is not supported by Adzuna."
            )
        return normalized

    def _status_exception(self, response: httpx.Response, endpoint: str) -> Exception:
        status = response.status_code
        if status in (401, 403):
            return AdzunaAuthError(
                f"Adzuna authentication failed with status {status} on {endpoint}."
            )
        if status == 429:
            return AdzunaRateLimitError(
                f"Adzuna rate limit exceeded (429) on {endpoint}."
            )
        if 500 <= status < 600:
            return AdzunaServerError(
                f"Adzuna server error ({status}) on {endpoint}."
            )
        return AdzunaRequestError(
            f"Adzuna request failed with status {status} on {endpoint}."
        )

    def _consume_call_budget(self) -> None:
        if self._api_calls_used >= self._config.max_api_calls:
            raise AdzunaCallCapError(
                f"Reached Adzuna HTTP call cap ({self._config.max_api_calls})."
            )
        if self._usage_ledger is not None:
            quota = SourceQuota(
                monthly_limit=self._config.adzuna_monthly_limit,
                per_minute_limit=self._config.adzuna_per_minute_limit,
                already_used=self._config.adzuna_already_used,
            )
            try:
                self._usage_ledger.check_and_record("adzuna", quota, units=1)
            except UsageLimitError as exc:
                raise AdzunaCallCapError(str(exc)) from None
        self._api_calls_used += 1

    def _perform_get(self, endpoint: str, params: Mapping[str, Any]) -> dict[str, Any]:
        return execute_get_json(
            http_client=self._http,
            endpoint=endpoint,
            params=params,
            headers=None,
            secrets=self._secrets,
            max_retries=self._config.max_retries,
            max_timeout_retries=self._config.max_timeout_retries,
            backoff_base_seconds=self._config.backoff_base_seconds,
            backoff_max_seconds=self._config.backoff_max_seconds,
            sleep_fn=self._sleep_fn,
            before_attempt=self._consume_call_budget,
            on_timeout=lambda detail: AdzunaTimeoutError(
                f"Adzuna request timed out on {endpoint}: {detail}"
            ),
            on_transport_error=lambda detail: AdzunaRequestError(
                f"Adzuna transport error on {endpoint}: {detail}"
            ),
            on_invalid_json=lambda msg: AdzunaRequestError(msg),
            on_status_error=self._status_exception,
            validate_payload=validate_adzuna_payload,
        )

    def fetch_page_raw(
        self,
        *,
        country: str,
        what: str,
        where: str | None = None,
        page: int = 1,
        results_per_page: int | None = None,
        distance: int | None = None,
        max_days_old: int | None = None,
        salary_min: float | None = None,
        salary_max: float | None = None,
    ) -> dict[str, Any]:
        """Fetch one raw JSON page from Adzuna, checking cache before HTTP."""
        normalized_country = self._validate_country(country)
        if page < 1:
            raise ValueError("Adzuna page number must be >= 1.")
        if max_days_old is not None and max_days_old < 1:
            raise AdzunaRequestError("Adzuna max_days_old must be >= 1.")

        per_page = results_per_page or self._config.results_per_page
        endpoint = f"{ADZUNA_BASE_URL}/{normalized_country}/search/{page}"
        query_params: dict[str, Any] = {
            "app_id": self._app_id,
            "app_key": self._app_key,
            "what": what,
            "results_per_page": per_page,
            "content-type": "application/json",
        }
        if where is not None:
            query_params["where"] = where
        if distance is not None:
            query_params["distance"] = distance
        if max_days_old is not None:
            query_params["max_days_old"] = max_days_old
        if salary_min is not None:
            query_params["salary_min"] = salary_min
        if salary_max is not None:
            query_params["salary_max"] = salary_max

        cache_key = build_cache_key(endpoint, query_params)
        if self._cache is not None:
            cached = self._cache.get(cache_key)
            if cached is not None:
                validate_adzuna_payload(cached)
                self._cache_hits += 1
                return cached

        payload = self._perform_get(endpoint, query_params)
        if self._cache is not None:
            self._cache.set(cache_key, payload)
        return payload

    def search(
        self,
        *,
        country: str,
        what: str,
        where: str | None = None,
        distance: int | None = None,
        max_days_old: int | None = None,
        results_per_page: int | None = None,
        max_pages: int | None = None,
        salary_min: float | None = None,
        salary_max: float | None = None,
        infer_salary_metadata: bool = True,
    ) -> SourceSearchResult:
        """Paginate through Adzuna results and adapt them into JobPostings."""
        normalized_country = self._validate_country(country)
        per_page = results_per_page or self._config.results_per_page
        page_limit = max_pages or self._config.max_pages_per_query
        calls_before = self._api_calls_used
        hits_before = self._cache_hits

        postings: list[JobPosting] = []
        total_matches: int | None = None
        pages_fetched = 0
        skipped_malformed = 0
        warnings: list[str] = []

        for page in range(1, page_limit + 1):
            try:
                payload = self.fetch_page_raw(
                    country=normalized_country,
                    what=what,
                    where=where,
                    page=page,
                    results_per_page=per_page,
                    distance=distance,
                    max_days_old=max_days_old,
                    salary_min=salary_min,
                    salary_max=salary_max,
                )

                raw_count = payload.get("count")
                if isinstance(raw_count, int) and total_matches is None:
                    total_matches = raw_count

                raw_results = payload["results"]
                if not raw_results:
                    pages_fetched += 1
                    break

                page_postings: list[JobPosting] = []
                page_skipped = 0
                for raw_job in raw_results:
                    if not isinstance(raw_job, Mapping):
                        page_skipped += 1
                        continue
                    try:
                        page_postings.append(
                            adapt_adzuna_job(
                                raw_job,
                                country=normalized_country,
                                infer_salary_metadata=infer_salary_metadata,
                            )
                        )
                    except (AdzunaRequestError, ValueError):
                        page_skipped += 1

                if not page_postings:
                    raise AdzunaRequestError(
                        f"All {page_skipped} items on Adzuna page {page} were malformed."
                    )

                postings.extend(page_postings)
                skipped_malformed += page_skipped
                pages_fetched += 1

                if len(raw_results) < per_page:
                    break
                if total_matches is not None and len(postings) + skipped_malformed >= total_matches:
                    break
            except AdzunaError as exc:
                if pages_fetched == 0:
                    raise
                warnings.append(
                    f"Stopped Adzuna pagination on page {page} ({type(exc).__name__}: {exc}); returning {len(postings)} earlier postings."
                )
                break

        if skipped_malformed > 0:
            warnings.append(f"Skipped {skipped_malformed} malformed Adzuna job(s).")

        calls_delta = self._api_calls_used - calls_before
        hits_delta = self._cache_hits - hits_before
        assumptions = _collect_inference_assumptions(postings, normalized_country)
        return SourceSearchResult(
            source=self.source_name,
            postings=postings,
            total_matches=total_matches,
            from_cache=(calls_delta == 0 and hits_delta > 0),
            pages_fetched=pages_fetched,
            api_calls_used=calls_delta,
            cache_hits=hits_delta,
            skipped_malformed=skipped_malformed,
            warnings=warnings,
            assumptions=assumptions,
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
        return self.search(
            country=request.country,
            what=request.role,
            where=request.location,
            distance=distance,
            max_days_old=max_days_old,
            max_pages=max_pages,
        )
