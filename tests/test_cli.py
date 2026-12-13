"""Tests for scout.cli flags, saved-jobs mode, and Gemini config."""

import json
from pathlib import Path

import pytest

from scout import cli
from scout.config import ScoutConfig
from scout.services.llm import FakeScoutLLM, create_gemini_llm


def test_cli_offline_uses_saved_jobs_does_not_write_ledger_and_marks_not_live(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir(parents=True)
    ledger_path = tmp_path / "usage_ledger.json"

    (probe_dir / "adzuna_raw.json").write_text(
        json.dumps(
            {
                "count": 636,
                "results": [
                    {
                        "id": "az_1",
                        "title": "Data Analyst",
                        "company": {"display_name": "Acme"},
                        "location": {"display_name": "Bengaluru"},
                        "description": "SQL and Python",
                        "redirect_url": "https://adzuna.in/1",
                        "created": "2026-12-01T00:00:00Z",
                        "salary_min": 800000,
                        "salary_max": 1000000,
                        "salary_is_predicted": "0",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (probe_dir / "jsearch_raw.json").write_text(
        json.dumps(
            {
                "status": "OK",
                "data": {
                    "jobs": [
                        {
                            "job_id": "js_1",
                            "job_title": "Data Analyst",
                            "employer_name": "Beta Corp",
                            "job_location": "Bengaluru, Karnataka",
                            "job_description": "Full BI and SQL description",
                            "job_apply_link": "https://example.com/js1",
                            "job_posted_at_datetime_utc": "2026-12-01T00:00:00Z",
                        }
                    ],
                    "cursor": "c1",
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = ScoutConfig(
        probe_cache_dir=probe_dir,
        usage_ledger_path=ledger_path,
        output_dir=tmp_path / "outputs",
        min_relevant_postings=2,
    )
    result = cli.run_cli_session(
        "Data Analyst, Bangalore",
        saved_jobs=True,
        fake_llm=True,
        config=cfg,
    )

    assert result["total_matches"] == 636
    assert len(result["relevant_postings"]) == 2
    assert "[SAVED DATA - NOT LIVE]" in result["brief"]
    assert any("saved probe files" in a for a in result["assumptions"])
    assert not ledger_path.exists()

    # Also verify CLI main() stdout explicitly says data is saved, not live
    monkeypatch.setattr(
        cli,
        "run_cli_session",
        lambda req, **kwargs: {
            "brief": "[SAVED DATA - NOT LIVE] Brief stub",
            "total_matches": 636,
            "relevant_postings": [1, 2],
            "assumptions": ["Data source: saved probe files (.cache/probe/) — not live API data."],
            "errors": [],
            "audit_log": ["intake: ok"],
        },
    )
    exit_code = cli.main(["Data Analyst, Bangalore", "--offline"])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "SAVED PROBE DATA" in out
    assert "not live API results" in out


def test_cli_saved_jobs_separate_from_fake_llm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    live_llm_called = False

    def fake_create_live(_: ScoutConfig) -> FakeScoutLLM:
        nonlocal live_llm_called
        live_llm_called = True
        return FakeScoutLLM()

    monkeypatch.setattr(cli, "create_live_llm", fake_create_live)
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir(parents=True)
    ledger_path = tmp_path / "usage_ledger.json"
    (probe_dir / "adzuna_raw.json").write_text(
        json.dumps(
            {
                "count": 10,
                "results": [
                    {
                        "id": "az_1",
                        "title": "Data Analyst",
                        "location": {"display_name": "Bengaluru"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    cfg = ScoutConfig(
        probe_cache_dir=probe_dir,
        usage_ledger_path=ledger_path,
        output_dir=tmp_path / "outputs",
        min_relevant_postings=1,
    )
    result = cli.run_cli_session(
        "Data Analyst, Bangalore",
        saved_jobs=True,
        fake_llm=False,
        config=cfg,
    )

    assert live_llm_called is True
    assert len(result["relevant_postings"]) == 1
    assert not ledger_path.exists()


def test_config_omits_temperature_for_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ScoutConfig()
    assert not hasattr(cfg, "llm_temperature")

    captured_kwargs: dict[str, object] = {}

    class _DummyGemini:
        def __init__(self, **kwargs: object) -> None:
            captured_kwargs.update(kwargs)

    import scout.services.llm as llm_mod

    monkeypatch.setattr(llm_mod, "ChatGoogleGenerativeAI", _DummyGemini)
    create_gemini_llm(cfg, api_key="fake-gemini-key")

    assert "temperature" not in captured_kwargs
    assert captured_kwargs["model"] == "gemini-3.5-flash-lite"
    assert captured_kwargs["max_retries"] == 1
