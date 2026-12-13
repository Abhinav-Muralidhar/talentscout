"""Tests for AdzunaClient, response adapter, retry/backoff, and key redaction."""

import logging
import traceback
from pathlib import Path

import httpx
import pytest

from scout.config import ScoutConfig
from scout.schemas import JobPosting, parse_salary_is_predicted
from scout.services.adzuna import (
    AdzunaAuthError,
    AdzunaCallCapError,
    AdzunaClient,
    AdzunaRateLimitError,
    AdzunaRequestError,
    AdzunaServerError,
    AdzunaTimeoutError,
    UnsupportedCountryError,
    adapt_adzuna_job,
)
from scout.services.cache import FileCache

SECRET_ID = "secret_app_id_987"
SECRET_KEY = "secret_app_key_654"


def _sample_job(
    job_id: str = "101",
    *,
    salary_is_predicted: object = "0",
    include_salary: bool = True,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": job_id,
        "title": "Data Analyst",
        "company": {"display_name": "Acme Corp"},
        "location": {"display_name": "Bengaluru, Karnataka"},
        "description": "Analyze hiring datasets and build KPI dashboards.",
        "redirect_url": f"https://www.adzuna.in/details/{job_id}",
        "created": "2026-12-01T10:00:00Z",
    }
    if salary_is_predicted is not None:
        payload["salary_is_predicted"] = salary_is_predicted
    if include_salary:
        payload["salary_min"] = 900000
        payload["salary_max"] = 1200000
    return payload


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("0", False),
        ("1", True),
        (0, False),
        (1, True),
        (False, False),
        (True, True),
        (None, False),
    ],
)
def test_salary_is_predicted_parsing(raw_value: object, expected: bool) -> None:
    assert parse_salary_is_predicted(raw_value) is expected
    posting = JobPosting(
        id="1",
        title="Analyst",
        location="Bengaluru",
        url="https://example.com/1",
        created_at="2026-12-01T00:00:00Z",
        salary_is_predicted=raw_value,
    )
    assert posting.salary_is_predicted is expected


def test_adapter_handles_salary_is_predicted_strings_and_missing() -> None:
    p_zero = adapt_adzuna_job(_sample_job("1", salary_is_predicted="0"), country="in")
    p_one = adapt_adzuna_job(_sample_job("2", salary_is_predicted="1"), country="in")
    p_missing = adapt_adzuna_job(_sample_job("3", salary_is_predicted=None), country="in")

    assert p_zero.salary_is_predicted is False
    assert p_one.salary_is_predicted is True
    assert p_missing.salary_is_predicted is False


def test_adapter_handles_missing_optional_fields() -> None:
    minimal = {"id": "555", "title": "Junior Data Analyst"}
    posting = adapt_adzuna_job(minimal, country="in")

    assert posting.id == "555"
    assert posting.title == "Junior Data Analyst"
    assert posting.company is None
    assert posting.location == "Unknown"
    assert posting.description == ""
    assert posting.url == ""
    assert posting.created_at == ""
    assert posting.salary_min is None
    assert posting.salary_max is None
    assert posting.salary_period is None
    assert posting.currency is None
    assert posting.salary_is_predicted is False
    assert posting.salary_period_inferred is False
    assert posting.currency_inferred is False


def test_adapter_marks_inferred_salary_period_and_currency() -> None:
    job = _sample_job("10", include_salary=True)
    posting = adapt_adzuna_job(job, country="in")

    assert posting.salary_period == "annual"
    assert posting.salary_period_inferred is True
    assert posting.currency == "INR"
    assert posting.currency_inferred is True


def test_adapter_treats_zero_or_negative_salary_as_none() -> None:
    job = _sample_job("11", include_salary=False)
    job["salary_min"] = 0
    job["salary_max"] = -50000
    posting = adapt_adzuna_job(job, country="in")

    assert posting.salary_min is None
    assert posting.salary_max is None
    assert posting.salary_period is None
    assert posting.currency is None
    assert posting.salary_period_inferred is False
    assert posting.currency_inferred is False


def test_401_and_403_raise_auth_error_without_retry_or_cache(tmp_path: Path) -> None:
    for status in (401, 403):
        attempts = 0

        def handler(request: httpx.Request, code: int = status) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            return httpx.Response(code, json={"error": "unauthorized"})

        cache = FileCache(tmp_path / f"cache_{status}")
        with AdzunaClient(
            app_id=SECRET_ID,
            app_key=SECRET_KEY,
            cache=cache,
            transport=httpx.MockTransport(handler),
            sleep_fn=lambda _: None,
        ) as client:
            with pytest.raises(AdzunaAuthError):
                client.search(country="in", what="Data Analyst", where="Bengaluru")
            assert client.api_calls_used == 1

        assert attempts == 1
        assert list((tmp_path / f"cache_{status}").glob("*.json")) == []


def test_adzuna_unrecognised_shape_raises_and_never_caches(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"count": 0, "mean": 999999})

    cache = FileCache(tmp_path / "cache")
    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        cache=cache,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(AdzunaRequestError, match="missing 'results' list"):
            client.search(country="in", what="Data Analyst")

    assert list((tmp_path / "cache").glob("*.json")) == []


def test_429_retries_with_backoff_then_succeeds() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(429, json={"error": "rate_limited"})
        return httpx.Response(
            200,
            json={"count": 1, "results": [_sample_job("77", include_salary=True)]},
        )

    config = ScoutConfig(max_retries=3, backoff_base_seconds=0.5, backoff_max_seconds=4.0)
    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        config=config,
        transport=httpx.MockTransport(handler),
        sleep_fn=sleeps.append,
    ) as client:
        result = client.search(country="in", what="Data Analyst", where="Bengaluru")

    assert attempts == 3
    assert sleeps == [0.5, 1.0]
    assert result.api_calls_used == 3
    assert len(result.postings) == 1
    assert len(result.assumptions) == 2


def test_429_exhausted_raises_rate_limit_error() -> None:
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "1.5"}, json={"error": "slow down"})

    config = ScoutConfig(max_retries=2, backoff_base_seconds=0.5, backoff_max_seconds=4.0)
    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        config=config,
        transport=httpx.MockTransport(handler),
        sleep_fn=sleeps.append,
    ) as client:
        with pytest.raises(AdzunaRateLimitError):
            client.search(country="in", what="Data Analyst")
        assert client.api_calls_used == 3

    assert sleeps == [1.5, 1.5]


def test_5xx_retries_and_400_does_not_retry() -> None:
    server_attempts = 0

    def server_handler(request: httpx.Request) -> httpx.Response:
        nonlocal server_attempts
        server_attempts += 1
        return httpx.Response(503, text="unavailable")

    config = ScoutConfig(max_retries=1)
    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        config=config,
        transport=httpx.MockTransport(server_handler),
        sleep_fn=lambda _: None,
    ) as client:
        with pytest.raises(AdzunaServerError):
            client.search(country="in", what="Data Analyst")
    assert server_attempts == 2

    client_attempts = 0

    def bad_request_handler(request: httpx.Request) -> httpx.Response:
        nonlocal client_attempts
        client_attempts += 1
        return httpx.Response(400, text="bad request")

    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        config=config,
        transport=httpx.MockTransport(bad_request_handler),
        sleep_fn=lambda _: None,
    ) as client:
        with pytest.raises(AdzunaRequestError):
            client.search(country="in", what="Data Analyst")
    assert client_attempts == 1


def test_timeout_retries_once_with_backoff_and_traceback_has_no_keys(
    caplog: pytest.LogCaptureFixture,
) -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ReadTimeout(f"Timed out fetching {request.url}", request=request)

    caplog.set_level(logging.INFO, logger="httpx")
    config = ScoutConfig(max_timeout_retries=1, backoff_base_seconds=0.5)
    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        config=config,
        transport=httpx.MockTransport(handler),
        sleep_fn=sleeps.append,
    ) as client:
        tb_text = ""
        err_text = ""
        try:
            client.search(country="in", what="Data Analyst", where="Bangalore")
        except AdzunaTimeoutError as exc:
            err_text = str(exc)
            tb_text = traceback.format_exc()
        assert client.api_calls_used == 2

    assert attempts == 2
    assert sleeps == [0.5]
    assert err_text
    assert SECRET_ID not in err_text
    assert SECRET_KEY not in err_text
    assert SECRET_ID not in tb_text
    assert SECRET_KEY not in tb_text
    assert SECRET_ID not in caplog.text
    assert SECRET_KEY not in caplog.text


def test_unsupported_country_raises_without_http_calls() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"results": []})

    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(UnsupportedCountryError):
            client.search(country="zz", what="Data Analyst")

    assert called is False


def test_call_cap_counts_retries_but_not_cache_hits(tmp_path: Path) -> None:
    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        if http_calls == 1:
            return httpx.Response(429, json={"error": "retry"})
        return httpx.Response(
            200,
            json={"count": 1, "results": [_sample_job("1", include_salary=False)]},
        )

    cache = FileCache(tmp_path / "cache")
    config = ScoutConfig(max_api_calls=2, max_retries=2)

    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        config=config,
        cache=cache,
        transport=httpx.MockTransport(handler),
        sleep_fn=lambda _: None,
    ) as client:
        first = client.search(country="in", what="Data Analyst", where="Bengaluru")
        second = client.search(country="in", what="Data Analyst", where="Bengaluru")

        assert first.api_calls_used == 2
        assert first.cache_hits == 0
        assert second.api_calls_used == 0
        assert second.cache_hits == 1
        assert client.api_calls_used == 2
        assert client.cache_hits == 1

        with pytest.raises(AdzunaCallCapError):
            client.search(country="in", what="Data Engineer", where="Bengaluru")

    assert http_calls == 2
    cache_files = list((tmp_path / "cache").glob("*.json"))
    assert len(cache_files) == 1
    cache_contents = cache_files[0].read_text(encoding="utf-8")
    assert SECRET_ID not in cache_contents
    assert SECRET_KEY not in cache_contents


def test_pagination_stops_when_results_exhausted() -> None:
    pages_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        pages_seen.append(request.url.path)
        if request.url.path.endswith("/search/1"):
            return httpx.Response(
                200,
                json={
                    "count": 3,
                    "results": [
                        _sample_job("1", include_salary=False),
                        _sample_job("2", include_salary=False),
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "count": 3,
                "results": [_sample_job("3", include_salary=False)],
            },
        )

    config = ScoutConfig(results_per_page=2, max_pages_per_query=5)
    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        config=config,
        transport=httpx.MockTransport(handler),
    ) as client:
        result = client.search(country="in", what="Data Analyst")

    assert pages_seen == [
        "/v1/api/jobs/in/search/1",
        "/v1/api/jobs/in/search/2",
    ]
    assert result.pages_fetched == 2
    assert [posting.id for posting in result.postings] == ["1", "2", "3"]


def test_adzuna_skips_malformed_jobs_and_raises_if_all_malformed() -> None:
    def mixed_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": 2,
                "results": [
                    {"id": "", "title": "Missing ID"},
                    _sample_job("good_1", include_salary=False),
                ],
            },
        )

    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        transport=httpx.MockTransport(mixed_handler),
    ) as client:
        result = client.search(country="in", what="Data Analyst")

    assert [p.id for p in result.postings] == ["good_1"]
    assert result.skipped_malformed == 1
    assert any("Skipped 1 malformed Adzuna job(s)." in w for w in result.warnings)

    def all_bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"count": 2, "results": [{"id": "1"}, {"title": "No ID"}]},
        )

    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        transport=httpx.MockTransport(all_bad_handler),
    ) as client:
        with pytest.raises(AdzunaRequestError, match="All 2 items"):
            client.search(country="in", what="Data Analyst")


def test_adzuna_later_page_failure_returns_earlier_results_with_warning() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/search/1"):
            return httpx.Response(
                200,
                json={"count": 4, "results": [_sample_job("p1_1"), _sample_job("p1_2")]},
            )
        return httpx.Response(500, json={"error": "server boom"})

    config = ScoutConfig(results_per_page=2, max_pages_per_query=3, max_retries=0)
    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        config=config,
        transport=httpx.MockTransport(handler),
    ) as client:
        result = client.search(country="in", what="Data Analyst")

    assert [p.id for p in result.postings] == ["p1_1", "p1_2"]
    assert result.pages_fetched == 1
    assert len(result.warnings) == 1
    assert "page 2" in result.warnings[0]


def test_adzuna_default_50_per_page_max_days_old_and_optional_distance() -> None:
    from scout.schemas import HiringRequest

    seen_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params.append(dict(request.url.params))
        return httpx.Response(200, json={"count": 0, "results": []})

    with AdzunaClient(
        app_id=SECRET_ID,
        app_key=SECRET_KEY,
        transport=httpx.MockTransport(handler),
    ) as client:
        req_state = HiringRequest(
            role="Data Analyst",
            country="in",
            location="Karnataka",
            location_scope="state",
        )
        client.search_request(req_state, distance=None, max_days_old=7)
        req_city = HiringRequest(
            role="Data Analyst",
            country="in",
            location="Bengaluru",
            location_scope="city",
        )
        client.search_request(req_city, distance=50, max_days_old=14)

    assert seen_params[0]["results_per_page"] == "50"
    assert seen_params[0]["max_days_old"] == "7"
    assert "distance" not in seen_params[0]
    assert seen_params[1]["distance"] == "50"
    assert seen_params[1]["max_days_old"] == "14"
