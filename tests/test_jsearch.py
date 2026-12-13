"""Tests for JSearchClient, real-shape parsing, validation, and secret redaction."""

import logging
import traceback
from pathlib import Path

import httpx
import pytest

from scout.config import ScoutConfig
from scout.schemas import HiringRequest
from scout.services.cache import FileCache
from scout.services.jsearch import (
    JSearchAuthError,
    JSearchClient,
    JSearchCreditCapError,
    JSearchRateLimitError,
    JSearchRequestError,
    JSearchTimeoutError,
    adapt_jsearch_job,
)
from scout.services.usage import UsageLedger

SECRET_JSEARCH_KEY = "jsearch_secret_key_789"


def _sample_jsearch_job(
    job_id: str = "job_1",
    *,
    publisher: str = "ExampleBoard",
    min_salary: float | None = None,
    max_salary: float | None = None,
    salary_period: str | None = None,
) -> dict[str, object]:
    return {
        "job_id": job_id,
        "job_title": "Data Analyst",
        "employer_name": "Example Corp",
        "job_publisher": publisher,
        "job_location": "Bengaluru, Karnataka",
        "job_city": "Bengaluru",
        "job_state": "Karnataka",
        "job_country": "IN",
        "job_is_remote": False,
        "job_description": "Build SQL dashboards and analyze product metrics.",
        "job_apply_link": f"https://example.com/apply/{job_id}",
        "job_posted_at_datetime_utc": "2026-12-01T00:00:00.000Z",
        "job_salary": None,
        "job_salary_string": None,
        "job_min_salary": min_salary,
        "job_max_salary": max_salary,
        "job_salary_period": salary_period,
    }


def _jsearch_page(
    jobs: list[dict[str, object]],
    *,
    cursor: str | None = None,
) -> dict[str, object]:
    data_obj: dict[str, object] = {"jobs": jobs}
    if cursor is not None:
        data_obj["cursor"] = cursor
    return {
        "status": "OK",
        "request_id": "req-anonymised-001",
        "parameters": {
            "query": "Data Analyst in Bangalore",
            "num_pages": 1,
            "country": "in",
            "language": "en",
        },
        "data": data_obj,
    }


def test_jsearch_trimmed_real_shape_and_salary_fields() -> None:
    real_shape_payload = _jsearch_page(
        [
            _sample_jsearch_job(
                "anon_real_1",
                publisher="ExampleCareers",
                min_salary=900000,
                max_salary=1400000,
                salary_period="YEAR",
            ),
            _sample_jsearch_job(
                "anon_real_2",
                publisher="ExampleBoard",
                min_salary=0,
                max_salary=-100,
                salary_period=None,
            ),
        ],
        cursor="opaque_cursor_token_123",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if "cursor" not in request.url.params:
            return httpx.Response(200, json=real_shape_payload)
        return httpx.Response(200, json=_jsearch_page([]))

    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        config=ScoutConfig(max_pages_per_query=2),
        transport=httpx.MockTransport(handler),
    ) as client:
        result = client.search(query="Data Analyst in Bangalore", country="in")

    assert len(result.postings) == 2
    first, second = result.postings
    assert first.id == "anon_real_1"
    assert first.salary_min == 900000.0
    assert first.salary_max == 1400000.0
    assert first.salary_period == "year"
    assert first.salary_period_inferred is False
    assert first.currency is None
    assert first.currency_inferred is False

    # 0 or negative salaries normalize to None
    assert second.salary_min is None
    assert second.salary_max is None
    assert second.salary_period is None


def test_jsearch_sends_header_auth_and_explicit_params() -> None:
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        if "cursor" not in request.url.params:
            return httpx.Response(
                200,
                json=_jsearch_page([_sample_jsearch_job("j1")], cursor="next_page_token"),
            )
        return httpx.Response(
            200,
            json=_jsearch_page([_sample_jsearch_job("j2", publisher="Indeed")]),
        )

    config = ScoutConfig(max_pages_per_query=3)
    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        config=config,
        transport=httpx.MockTransport(handler),
    ) as client:
        result = client.search(
            query="Data Analyst in Bangalore",
            country="IN",
            work_from_home=True,
            date_posted="week",
        )

    assert len(captured_requests) == 2
    first_req, second_req = captured_requests
    assert str(first_req.url).startswith("https://api.openwebninja.com/jsearch/search-v2")
    assert first_req.headers["x-api-key"] == SECRET_JSEARCH_KEY
    assert "x-api-key" not in first_req.url.params
    assert first_req.url.params["country"] == "in"
    assert first_req.url.params["work_from_home"] == "true"
    assert first_req.url.params["date_posted"] == "week"
    assert second_req.url.params["cursor"] == "next_page_token"

    assert result.source == "jsearch"
    assert result.total_matches is None
    assert result.from_cache is False
    assert result.pages_fetched == 2
    assert result.api_calls_used == 2
    assert [p.id for p in result.postings] == ["j1", "j2"]


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"status": "OK", "data": []},
        {"status": "OK", "data": {}},
        {"status": "OK", "data": {"jobs": "not-a-list"}},
        {"status": "OK"},
    ],
)
def test_jsearch_unrecognised_shape_raises_and_never_caches(
    bad_payload: dict[str, object],
    tmp_path: Path,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=bad_payload)

    cache = FileCache(tmp_path / "cache")
    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        cache=cache,
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(JSearchRequestError, match="Unrecognised JSearch response shape"):
            client.search(query="Data Analyst in Bangalore", country="in")

    assert list((tmp_path / "cache").glob("*.json")) == []


def test_jsearch_disallows_salary_estimate_endpoints() -> None:
    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})),
    ) as client:
        with pytest.raises(ValueError, match="only /search-v2 is allowed"):
            client._endpoint_url("/estimated-salary")


def test_jsearch_validates_country_and_date_posted() -> None:
    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})),
    ) as client:
        with pytest.raises(JSearchRequestError):
            client.fetch_page_raw(query="Data Analyst", country="india")
        with pytest.raises(JSearchRequestError):
            client.fetch_page_raw(query="Data Analyst", country="in", date_posted="year")


def test_jsearch_adapter_handles_missing_optional_fields() -> None:
    posting = adapt_jsearch_job(
        {
            "job_id": "abc",
            "job_title": "BI Analyst",
            "job_city": "Bengaluru",
            "job_country": "IN",
        }
    )
    assert posting.id == "abc"
    assert posting.source == "jsearch"
    assert posting.company is None
    assert posting.location == "Bengaluru, IN"
    assert posting.description == ""
    assert posting.url == ""
    assert posting.created_at == ""
    assert posting.salary_period is None
    assert posting.currency is None


def test_jsearch_credit_cap_cache_and_persisted_usage(tmp_path: Path) -> None:
    http_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(
            200,
            json=_jsearch_page([_sample_jsearch_job(f"j_{http_calls}")]),
        )

    cache = FileCache(tmp_path / "jsearch_cache")
    ledger = UsageLedger(tmp_path / "usage.json", clock=lambda: 1_765_600_000.0)
    config = ScoutConfig(jsearch_max_credits_per_run=2, jsearch_monthly_limit=3)

    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        config=config,
        cache=cache,
        usage_ledger=ledger,
        transport=httpx.MockTransport(handler),
    ) as client_one:
        first = client_one.search(query="Data Analyst in Bangalore", country="in")
        cached = client_one.search(query="Data Analyst in Bangalore", country="in")
        second = client_one.search(query="Data Engineer in Bangalore", country="in")

        assert first.from_cache is False
        assert first.api_calls_used == 1
        assert first.cache_hits == 0
        assert cached.from_cache is True
        assert cached.api_calls_used == 0
        assert cached.cache_hits == 1
        assert second.api_calls_used == 1
        assert second.cache_hits == 0
        assert client_one.credits_used == 2
        assert client_one.cache_hits == 1
        with pytest.raises(JSearchCreditCapError):
            client_one.search(query="ML Engineer in Bangalore", country="in")

    assert http_calls == 2
    assert ledger.get_monthly_used("jsearch") == 2

    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        config=config,
        usage_ledger=ledger,
        transport=httpx.MockTransport(handler),
    ) as client_two:
        third = client_two.search(query="Analytics Engineer in Bangalore", country="in")
        assert third.api_calls_used == 1
        with pytest.raises(JSearchCreditCapError):
            client_two.search(query="Product Analyst in Bangalore", country="in")

    assert ledger.get_monthly_used("jsearch") == 3
    cache_files = list((tmp_path / "jsearch_cache").glob("*.json"))
    assert len(cache_files) == 2
    for cache_file in cache_files:
        assert SECRET_JSEARCH_KEY not in cache_file.read_text(encoding="utf-8")


def test_jsearch_auth_401_403_rate_limit_and_timeout_retry_no_key_leak(
    caplog: pytest.LogCaptureFixture,
) -> None:
    for status in (401, 403):
        auth_attempts = 0

        def auth_handler(request: httpx.Request, code: int = status) -> httpx.Response:
            nonlocal auth_attempts
            auth_attempts += 1
            return httpx.Response(code, json={"message": "invalid key"})

        with JSearchClient(
            api_key=SECRET_JSEARCH_KEY,
            transport=httpx.MockTransport(auth_handler),
        ) as client:
            with pytest.raises(JSearchAuthError):
                client.search(query="Data Analyst", country="in")
        assert auth_attempts == 1

    attempts = 0

    def retry_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, json={"message": "rate limit"})

    config = ScoutConfig(max_retries=1, jsearch_max_credits_per_run=5)
    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        config=config,
        transport=httpx.MockTransport(retry_handler),
        sleep_fn=lambda _: None,
    ) as client:
        with pytest.raises(JSearchRateLimitError):
            client.search(query="Data Analyst", country="in")
        assert client.credits_used == 2
    assert attempts == 2

    timeout_attempts = 0
    timeout_sleeps: list[float] = []

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        nonlocal timeout_attempts
        timeout_attempts += 1
        key = request.headers.get("x-api-key", "")
        raise httpx.ReadTimeout(f"Timeout with x-api-key={key}", request=request)

    caplog.set_level(logging.INFO, logger="httpx")
    timeout_config = ScoutConfig(max_timeout_retries=1, backoff_base_seconds=0.5)
    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        config=timeout_config,
        transport=httpx.MockTransport(timeout_handler),
        sleep_fn=timeout_sleeps.append,
    ) as client:
        err_text = ""
        tb_text = ""
        try:
            client.search_request(
                HiringRequest(role="Data Analyst", country="in", location="Bangalore")
            )
        except JSearchTimeoutError as exc:
            err_text = str(exc)
            tb_text = traceback.format_exc()
        assert client.credits_used == 2

    assert timeout_attempts == 2
    assert timeout_sleeps == [0.5]
    assert err_text
    assert SECRET_JSEARCH_KEY not in err_text
    assert SECRET_JSEARCH_KEY not in tb_text
    assert SECRET_JSEARCH_KEY not in caplog.text


def test_jsearch_skips_malformed_jobs_and_raises_if_all_malformed() -> None:
    def mixed_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_jsearch_page(
                [
                    {"job_id": "bad_only"},
                    _sample_jsearch_job("good_1"),
                ]
            ),
        )

    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        transport=httpx.MockTransport(mixed_handler),
    ) as client:
        result = client.search(query="Data Analyst in Bangalore", country="in")

    assert [p.id for p in result.postings] == ["good_1"]
    assert result.skipped_malformed == 1
    assert any("Skipped 1 malformed JSearch job(s)." in w for w in result.warnings)

    def all_bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_jsearch_page([{"job_id": "missing_title"}]))

    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        transport=httpx.MockTransport(all_bad_handler),
    ) as client:
        with pytest.raises(JSearchRequestError, match="All 1 items"):
            client.search(query="Data Analyst in Bangalore", country="in")


def test_jsearch_later_page_failure_returns_earlier_results_with_warning() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "cursor" not in request.url.params:
            return httpx.Response(
                200,
                json=_jsearch_page([_sample_jsearch_job("p1_1")], cursor="page2_cur"),
            )
        return httpx.Response(502, json={"message": "bad gateway"})

    config = ScoutConfig(max_pages_per_query=3, max_retries=0)
    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        config=config,
        transport=httpx.MockTransport(handler),
    ) as client:
        result = client.search(query="Data Analyst in Bangalore", country="in")

    assert [p.id for p in result.postings] == ["p1_1"]
    assert result.pages_fetched == 1
    assert len(result.warnings) == 1
    assert "page 2" in result.warnings[0]


@pytest.mark.parametrize(
    ("max_days_old", "expected_bucket", "expect_warning"),
    [
        (1, "today", False),
        (2, "3days", True),
        (3, "3days", False),
        (5, "week", True),
        (7, "week", False),
        (14, "month", True),
        (30, "month", False),
        (45, "all", True),
    ],
)
def test_jsearch_max_days_old_mapping_and_wider_bucket_warning(
    max_days_old: int,
    expected_bucket: str,
    expect_warning: bool,
) -> None:
    seen_date_posted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_date_posted.append(request.url.params["date_posted"])
        return httpx.Response(200, json=_jsearch_page([_sample_jsearch_job("j1")]))

    with JSearchClient(
        api_key=SECRET_JSEARCH_KEY,
        transport=httpx.MockTransport(handler),
    ) as client:
        req = HiringRequest(role="Data Analyst", country="in", location="Bangalore")
        result = client.search_request(req, distance=50, max_days_old=max_days_old)

    assert seen_date_posted == [expected_bucket]
    if expect_warning:
        assert len(result.warnings) == 1
        assert expected_bucket in result.warnings[0]
    else:
        assert result.warnings == []
