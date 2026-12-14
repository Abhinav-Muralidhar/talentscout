"""Tests for app.py Streamlit UI and session_state interrupt/resume behavior."""

import json
from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

import app as scout_app
from scout.cli import create_saved_jobs_sources
from scout.config import ScoutConfig
from scout.graph import build_graph
from scout.nodes.search import RunSources
from scout.services.adzuna import AdzunaClient
from scout.services.jsearch import JSearchClient
from scout.services.llm import FakeScoutLLM


def _fake_builder(tmp_path: Path):
    def _build(*, config: ScoutConfig, saved_jobs: bool, checkpointer):
        cfg = ScoutConfig(
            output_dir=tmp_path / "outputs",
            probe_cache_dir=config.probe_cache_dir,
            max_api_calls=3,
            adzuna_max_calls_per_run=3,
            jsearch_max_pages_per_search=1,
            jsearch_max_credits_per_run=5,
        )

        def source_factory() -> RunSources:
            if saved_jobs:
                return create_saved_jobs_sources(cfg)
            az = AdzunaClient(
                "id",
                "key",
                config=cfg,
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(
                        200,
                        json={
                            "count": 40,
                            "results": [
                                {
                                    "id": f"az_{i}",
                                    "title": "Senior Java Developer",
                                    "company": {"display_name": f"Co {i}"},
                                    "location": {"display_name": "Bengaluru"},
                                    "description": "Java backend services",
                                    "redirect_url": f"https://adzuna.in/{i}",
                                    "created": "2026-12-05T00:00:00Z",
                                    "salary_min": 1400000,
                                    "salary_max": 1800000,
                                    "salary_is_predicted": "0",
                                }
                                for i in range(20)
                            ],
                        },
                    )
                ),
            )
            js = JSearchClient(
                "jkey",
                config=cfg,
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(
                        200, json={"status": "OK", "data": {"jobs": []}}
                    )
                ),
            )
            return RunSources(adzuna=az, jsearch=js)

        return build_graph(
            llm=FakeScoutLLM(),
            source_factory=source_factory,
            config=cfg,
            checkpointer=checkpointer,
        )

    return _build


def test_app_session_helpers_interrupt_resume_and_never_restart(tmp_path: Path) -> None:
    session: dict = {}
    scout_app.ensure_session_state(session)
    assert session["use_saved_data"] is True
    initial_checkpointer = session["scout_checkpointer"]
    assert session["scout_thread_id"] is None

    session["use_saved_data"] = False
    builder_calls = 0

    def counting_builder(**kwargs):
        nonlocal builder_calls
        builder_calls += 1
        return _fake_builder(tmp_path)(**kwargs)

    cfg = ScoutConfig(output_dir=tmp_path / "outputs")
    scout_app.start_scout_run(
        "Senior Java Developer, remote",
        session,
        config=cfg,
        graph_builder=counting_builder,
    )
    assert builder_calls == 1
    assert session["awaiting_answer"] is True
    assert session["pending_questions"] == [
        "Which city, state, or country should we search in?"
    ]
    graph_obj = session["scout_graph"]
    thread_id = session["scout_thread_id"]
    assert graph_obj is not None
    assert thread_id

    # Guard prevents accidentally starting a second run while paused for clarification
    scout_app.start_scout_run(
        "Data Analyst, Bangalore",
        session,
        config=cfg,
        graph_builder=counting_builder,
    )
    assert builder_calls == 1
    assert session["scout_thread_id"] == thread_id
    assert "answer the pending clarification" in session["ui_error"].lower()

    # Resume uses exact same graph, checkpointer, and thread_id
    scout_app.resume_scout_run("Bangalore", session, config=cfg)
    assert session["scout_checkpointer"] is initial_checkpointer
    assert session["scout_graph"] is graph_obj
    assert session["scout_thread_id"] == thread_id
    assert session["awaiting_answer"] is False
    assert session["last_result"] is not None

    md_text, json_text, filename = scout_app.extract_brief_outputs(
        session["last_result"]
    )
    assert "# Talent Market Brief:" in md_text
    assert filename == "java_developer_brief.json"
    parsed_json = json.loads(json_text)
    assert parsed_json["request"]["role"] == "Java Developer"
    assert parsed_json["request"]["seniority"] == "Senior"
    assert parsed_json["request"]["work_mode"] == "remote"


def test_app_saved_data_missing_probe_shows_clear_error(tmp_path: Path) -> None:
    session: dict = {}
    scout_app.ensure_session_state(session)
    assert session["use_saved_data"] is True

    cfg = ScoutConfig(probe_cache_dir=tmp_path / "missing_probe")
    scout_app.start_scout_run("Data Analyst, Bangalore", session, config=cfg)
    assert session["scout_thread_id"] is None
    assert "probe_sources.py" in session["ui_error"]


def test_streamlit_apptest_interrupt_resume_and_outputs(tmp_path: Path) -> None:
    builder_calls = 0
    orig_build_graph = build_graph

    def spy_build_graph(*, llm, source_factory=None, config=None, checkpointer=None, clock=None):
        nonlocal builder_calls
        builder_calls += 1
        cfg = ScoutConfig(
            output_dir=tmp_path / "outputs",
            max_api_calls=3,
            adzuna_max_calls_per_run=3,
            jsearch_max_pages_per_search=1,
            jsearch_max_credits_per_run=5,
        )
        return orig_build_graph(
            llm=llm,
            source_factory=source_factory,
            config=cfg,
            checkpointer=checkpointer,
            clock=clock,
        )

    def fake_live_sources(_config: ScoutConfig) -> RunSources:
        cfg = ScoutConfig(
            max_api_calls=3,
            adzuna_max_calls_per_run=3,
            jsearch_max_pages_per_search=1,
            jsearch_max_credits_per_run=5,
        )
        return RunSources(
            adzuna=AdzunaClient(
                "id",
                "key",
                config=cfg,
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(
                        200,
                        json={
                            "count": 40,
                            "results": [
                                {
                                    "id": f"az_{i}",
                                    "title": "Senior Java Developer",
                                    "company": {"display_name": f"Co {i}"},
                                    "location": {"display_name": "Bengaluru"},
                                    "description": "Java backend services",
                                    "redirect_url": f"https://adzuna.in/{i}",
                                    "created": "2026-12-05T00:00:00Z",
                                    "salary_min": 1400000,
                                    "salary_max": 1800000,
                                    "salary_is_predicted": "0",
                                }
                                for i in range(20)
                            ],
                        },
                    )
                ),
            ),
            jsearch=JSearchClient(
                "jkey",
                config=cfg,
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(
                        200, json={"status": "OK", "data": {"jobs": []}}
                    )
                ),
            ),
        )

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    with (
        patch("scout.services.llm.create_live_llm", return_value=FakeScoutLLM()),
        patch("scout.graph.create_live_run_sources", side_effect=fake_live_sources),
        patch("scout.graph.build_graph", side_effect=spy_build_graph),
    ):
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        assert not at.exception

        # "Use saved data" is on by default
        assert len(at.checkbox) == 1
        assert at.checkbox[0].value is True

        # Switch off saved data for this mocked run without needing .cache/probe/
        at.checkbox[0].uncheck().run()
        assert builder_calls == 0

        # Submit ambiguous request -> pauses cleanly and preserves thread_id
        at.text_input("request_input").input("Senior Java Developer, remote")
        at.button[0].click().run()
        assert not at.exception
        assert not at.error, [e.value for e in at.error]
        assert at.session_state["use_saved_data"] is False
        assert builder_calls == 1
        assert at.session_state["awaiting_answer"] is True
        paused_thread_id = at.session_state["scout_thread_id"]
        paused_graph = at.session_state["scout_graph"]
        paused_cp = at.session_state["scout_checkpointer"]
        assert any(
            "Which city, state, or country" in md.value for md in at.markdown
        )

        # Resume on same thread_id via clarification answer box -> completes brief
        at.text_input("clarify_answer_input").input("Bangalore")
        at.button("FormSubmitter:scout_clarify_form-Submit Answer").click().run()
        assert not at.exception
        assert builder_calls == 1
        assert at.session_state["scout_thread_id"] == paused_thread_id
        assert at.session_state["scout_graph"] is paused_graph
        assert at.session_state["scout_checkpointer"] is paused_cp
        assert at.session_state["awaiting_answer"] is False

        # Markdown brief is displayed and JSON download payload is present
        assert any(
            "# Talent Market Brief: Java Developer (Bangalore, IN)" in md.value
            for md in at.markdown
        )
        assert len(at.get("download_button")) == 1

        # Triggering another widget rerun never starts a second run automatically
        at.run()
        assert builder_calls == 1
        assert at.session_state["scout_thread_id"] == paused_thread_id
