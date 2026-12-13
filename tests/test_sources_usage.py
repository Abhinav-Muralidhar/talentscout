"""Tests for UsageLedger quotas, JobSource fallback, and probe_sources isolation."""

from dataclasses import dataclass
import json
from pathlib import Path

import httpx
import pytest

from scripts.probe_sources import run_probe
from scout.config import ScoutConfig
from scout.schemas import HiringRequest, JobPosting
from scout.services.adzuna import AdzunaCallCapError, AdzunaClient
from scout.services.jsearch import JSearchClient
from scout.services.sources import (
    JobSource,
    SourceSearchResult,
    fetch_with_fallback,
)
from scout.services.usage import SourceQuota, UsageLedger, UsageLimitError


def _sample_posting(source: str, job_id: str) -> JobPosting:
    return JobPosting(
        id=job_id,
        source=source,
        title="Data Analyst",
        company="Acme Corp",
        location="Bengaluru",
        url=f"https://example.com/{job_id}",
        created_at="2026-12-10T00:00:00Z",
    )


def test_usage_ledger_monthly_baseline_and_per_minute_window(tmp_path: Path) -> None:
    now = 1_765_600_000.0
    ledger = UsageLedger(tmp_path / "usage.json", clock=lambda: now)
    adzuna_quota = SourceQuota(
        monthly_limit=25,
        per_minute_limit=5,
        already_used=20,
    )

    assert ledger.get_monthly_used("adzuna", already_used=20) == 20
    for expected_total in range(21, 26):
        assert ledger.check_and_record("adzuna", adzuna_quota) == expected_total

    # 26th monthly call hits monthly cap even if minute passes
    now += 120.0
    with pytest.raises(UsageLimitError, match="monthly quota"):
        ledger.check_and_record("adzuna", adzuna_quota)

    # Fresh ledger testing 5/min sliding window with plenty of monthly quota
    minute_ledger = UsageLedger(tmp_path / "minute_usage.json", clock=lambda: now)
    minute_quota = SourceQuota(monthly_limit=25, per_minute_limit=5, already_used=3)
    for _ in range(5):
        minute_ledger.check_and_record("adzuna", minute_quota)

    with pytest.raises(UsageLimitError, match="per-minute"):
        minute_ledger.check_and_record("adzuna", minute_quota)

    # Advance > 60 seconds: per-minute window clears, already_used baseline preserved
    now += 61.0
    assert minute_ledger.check_and_record("adzuna", minute_quota) == 9


def test_adzuna_client_enforces_persisted_ledger_limits(tmp_path: Path) -> None:
    ledger = UsageLedger(tmp_path / "usage.json", clock=lambda: 1_765_600_000.0)
    config = ScoutConfig(
        adzuna_monthly_limit=25,
        adzuna_per_minute_limit=5,
        adzuna_already_used=24,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "1",
                        "title": "Data Analyst",
                        "location": {"display_name": "Bengaluru"},
                    }
                ],
            },
        )

    with AdzunaClient(
        app_id="id_val",
        app_key="key_val",
        config=config,
        usage_ledger=ledger,
        transport=httpx.MockTransport(handler),
    ) as client:
        req = HiringRequest(role="Data Analyst", country="in", location="Bangalore")
        result = client.search_request(req, max_pages=1)
        assert result.source == "adzuna"
        assert result.total_matches == 1
        assert result.from_cache is False

        with pytest.raises(AdzunaCallCapError):
            client.search_request(req, max_pages=1)


def test_both_clients_implement_job_source_protocol() -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={}))
    with AdzunaClient("id", "key", transport=transport) as adzuna:
        with JSearchClient("jkey", transport=transport) as jsearch:
            assert isinstance(adzuna, JobSource)
            assert isinstance(jsearch, JobSource)


@dataclass
class _FakeSource:
    source_name: str
    outcome: SourceSearchResult | Exception

    def search_request(
        self,
        request: HiringRequest,
        *,
        distance: int | None = None,
        max_days_old: int | None = None,
        max_pages: int | None = None,
    ) -> SourceSearchResult:
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def test_fetch_with_fallback_tries_in_order_and_records_skips() -> None:
    request = HiringRequest(role="Data Analyst", country="in", location="Bangalore")

    empty_adzuna = _FakeSource(
        source_name="adzuna",
        outcome=SourceSearchResult(
            source="adzuna",
            postings=[],
            total_matches=0,
            from_cache=False,
            pages_fetched=1,
            api_calls_used=1,
            cache_hits=0,
        ),
    )
    failing_jsearch = _FakeSource(
        source_name="jsearch",
        outcome=RuntimeError("quota exhausted"),
    )
    working_backup = _FakeSource(
        source_name="backup",
        outcome=SourceSearchResult(
            source="backup",
            postings=[_sample_posting("backup", "b1")],
            total_matches=1,
            from_cache=True,
            pages_fetched=1,
            api_calls_used=0,
            cache_hits=1,
        ),
    )

    fallback = fetch_with_fallback(
        request,
        sources={"adzuna": empty_adzuna, "jsearch": failing_jsearch, "backup": working_backup},
        source_order=("missing_source", "adzuna", "jsearch", "backup"),
    )

    assert fallback.result is not None
    assert fallback.result.source == "backup"
    assert fallback.result.from_cache is True
    assert [(s.source, s.reason) for s in fallback.skipped] == [
        ("missing_source", "source not configured"),
        ("adzuna", "returned 0 postings"),
        ("jsearch", "RuntimeError: quota exhausted"),
    ]


def test_fetch_with_fallback_returns_none_when_all_sources_fail() -> None:
    request = HiringRequest(role="Data Analyst", country="in", location="Bangalore")
    failing_adzuna = _FakeSource("adzuna", AdzunaCallCapError("cap hit"))

    fallback = fetch_with_fallback(
        request,
        sources={"adzuna": failing_adzuna},
        source_order=("adzuna", "jsearch"),
    )

    assert fallback.result is None
    assert [(s.source, s.reason) for s in fallback.skipped] == [
        ("adzuna", "AdzunaCallCapError: cap hit"),
        ("jsearch", "source not configured"),
    ]


def test_probe_sources_isolates_failures_strips_keys_and_reuses_cache(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    probe_dir = tmp_path / "probe"
    config = ScoutConfig(probe_cache_dir=probe_dir)
    adzuna_calls = 0
    jsearch_calls = 0

    def failing_adzuna() -> dict[str, object]:
        nonlocal adzuna_calls
        adzuna_calls += 1
        raise RuntimeError("failed for app_key=secret_123")

    def working_jsearch() -> dict[str, object]:
        nonlocal jsearch_calls
        jsearch_calls += 1
        return {
            "status": "OK",
            "x-api-key": "secret_jsearch_456",
            "data": {
                "jobs": [
                    {
                        "job_id": "j1",
                        "job_title": "Data Analyst",
                        "job_publisher": "LinkedIn",
                        "job_description": "SQL and Python",
                        "job_min_salary": 900000,
                        "job_max_salary": 1200000,
                        "job_salary_period": "YEAR",
                        "job_salary_string": "9-12 LPA",
                    }
                ],
                "cursor": "cursor_1",
            },
        }

    first_outcomes = run_probe(
        config=config,
        adzuna_fetcher=failing_adzuna,
        jsearch_fetcher=working_jsearch,
        secrets=("secret_123", "secret_jsearch_456"),
    )

    assert adzuna_calls == 1
    assert jsearch_calls == 1
    assert first_outcomes["adzuna"].startswith("error:")
    assert "secret_123" not in first_outcomes["adzuna"]
    assert first_outcomes["jsearch"] == "fetched"

    saved_jsearch = probe_dir / "jsearch_raw.json"
    assert saved_jsearch.exists()
    saved_text = saved_jsearch.read_text(encoding="utf-8")
    assert "secret_jsearch_456" not in saved_text
    assert "x-api-key" not in json.loads(saved_text)
    assert not (probe_dir / "adzuna_raw.json").exists()

    # Rerun reads jsearch from .cache without calling working_jsearch again
    def working_adzuna() -> dict[str, object]:
        nonlocal adzuna_calls
        adzuna_calls += 1
        return {
            "count": 3,
            "mean": 999999,
            "results": [
                {
                    "id": "a1",
                    "title": "Data Analyst",
                    "company": {"display_name": "Acme"},
                    "description": "Dashboards",
                    "salary_min": 500000,
                    "salary_is_predicted": "0",
                },
                {
                    "id": "a2",
                    "title": "Predicted Salary Analyst",
                    "company": {"display_name": "Beta"},
                    "description": "Dashboards",
                    "salary_min": 600000,
                    "salary_is_predicted": "1",
                },
                {
                    "id": "a3",
                    "title": "Zero Salary Analyst",
                    "company": {"display_name": "Gamma"},
                    "description": "Dashboards",
                    "salary_min": 0,
                    "salary_is_predicted": "0",
                },
            ],
        }

    second_outcomes = run_probe(
        config=config,
        adzuna_fetcher=working_adzuna,
        jsearch_fetcher=working_jsearch,
    )
    output = capsys.readouterr().out

    assert adzuna_calls == 2
    assert jsearch_calls == 1
    assert second_outcomes == {"adzuna": "fetched", "jsearch": "cached"}
    assert "Salary coverage (>0 and not predicted): 1/3 (33.3%)" in output
    assert "Salary-related keys: ['salary_is_predicted', 'salary_min']" in output
    assert "Distinct job_salary_period values: ['YEAR']" in output
    assert "'job_salary_string': '9-12 LPA'" in output
    assert "999999" not in output
