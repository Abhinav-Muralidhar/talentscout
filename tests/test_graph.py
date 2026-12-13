"""End-to-end Milestone 2 LangGraph workflow tests using fakes (no live calls)."""

from pathlib import Path

import httpx
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout.config import ScoutConfig
from scout.graph import build_graph, create_live_run_sources, new_thread_config
from scout.nodes.search import RunSources
from scout.schemas import AssessmentOutput
from scout.services.adzuna import AdzunaClient
from scout.services.jsearch import JSearchClient
from scout.services.llm import FakeScoutLLM


def _make_adzuna_results(prefix: str, count: int, title: str = "Data Analyst") -> list[dict]:
    return [
        {
            "id": f"{prefix}_{i}",
            "title": title,
            "company": {"display_name": f"Company {prefix}_{i}"},
            "location": {"display_name": "Bengaluru"},
            "description": "Analyze data and build dashboards.",
            "redirect_url": f"https://adzuna.in/{prefix}_{i}",
            "created": "2026-12-01T00:00:00Z",
            "salary_min": 800000,
            "salary_max": 1200000,
            "salary_is_predicted": "0",
        }
        for i in range(count)
    ]


def _make_jsearch_results(prefix: str, count: int, title: str = "Data Analyst") -> list[dict]:
    return [
        {
            "job_id": f"{prefix}_{i}",
            "job_title": title,
            "employer_name": f"JS Corp {prefix}_{i}",
            "job_publisher": "LinkedIn",
            "job_location": "Bengaluru, Karnataka",
            "job_description": "Full detailed job description " * 20,
            "job_apply_link": f"https://example.com/{prefix}_{i}",
            "job_posted_at_datetime_utc": "2026-12-01T00:00:00Z",
        }
        for i in range(count)
    ]


def test_data_analyst_bangalore_does_not_ask_anything_and_fresh_clients(
    tmp_path: Path,
) -> None:
    created_client_pairs: list[tuple[int, int]] = []
    adzuna_requests: list[httpx.Request] = []

    def source_factory() -> RunSources:
        def az_handler(request: httpx.Request) -> httpx.Response:
            adzuna_requests.append(request)
            return httpx.Response(
                200,
                json={"count": 500, "results": _make_adzuna_results("az", 12)},
            )

        def js_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"status": "OK", "data": {"jobs": _make_jsearch_results("js", 10)}},
            )

        cfg = ScoutConfig(
            max_api_calls=3,
            adzuna_max_calls_per_run=3,
            jsearch_max_pages_per_search=2,
            jsearch_max_credits_per_run=5,
        )
        az = AdzunaClient("id", "key", config=cfg, transport=httpx.MockTransport(az_handler))
        js = JSearchClient("jkey", config=cfg, transport=httpx.MockTransport(js_handler))
        created_client_pairs.append((id(az), id(js)))
        return RunSources(adzuna=az, jsearch=js)

    graph = build_graph(
        llm=FakeScoutLLM(),
        source_factory=source_factory,
        config=ScoutConfig(output_dir=tmp_path / "outputs"),
    )

    run1 = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config=new_thread_config("clear-1"),
    )
    run2 = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config=new_thread_config("clear-2"),
    )

    assert len(created_client_pairs) == 2
    assert created_client_pairs[0] != created_client_pairs[1]
    assert run1["clarify_rounds"] == 0
    assert run1["qa_history"] == []
    assert run1["request"].role == "Data Analyst"
    assert run1["request"].country == "in"
    assert run1["request"].location == "Bangalore"
    assert run1["request"].location_scope == "city"
    assert run1["search_plan"].max_days_old == 30
    assert run1["search_plan"].distance == 50
    assert run1["search_plan"].target_count == 20
    assert run1["total_matches"] == 500
    assert len(run1["relevant_postings"]) == 22
    assert run1["broaden_attempts"] == 0
    assert adzuna_requests[0].url.params["max_days_old"] == "30"
    assert adzuna_requests[0].url.params["distance"] == "50"
    assert adzuna_requests[0].url.params["results_per_page"] == "50"

    expected_prefixes = [
        "intake:",
        "assess:",
        "plan:",
        "search:",
        "filter:",
        "extract_skills_batch",
        "extract_skills_batch",
        "analyse:",
        "brief:",
    ]
    assert [line.split(" ")[0] for line in run1["audit_log"]] == expected_prefixes
    assert len(run2["relevant_postings"]) == 22


def test_engineer_texas_interrupts_and_never_reasks_same_topic(tmp_path: Path) -> None:
    def source_factory() -> RunSources:
        cfg = ScoutConfig(max_api_calls=3, adzuna_max_calls_per_run=3)
        az = AdzunaClient(
            "id",
            "key",
            config=cfg,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    json={
                        "count": 80,
                        "results": _make_adzuna_results("tx", 20, title="Backend Software Engineer"),
                    },
                )
            ),
        )
        js = JSearchClient(
            "jkey",
            config=cfg,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"status": "OK", "data": {"jobs": []}})
            ),
        )
        return RunSources(adzuna=az, jsearch=js)

    # Even if LLM fails to set needs_clarification, code enforces generic-title & state checks
    graph = build_graph(
        llm=FakeScoutLLM(),
        source_factory=source_factory,
        config=ScoutConfig(output_dir=tmp_path / "outputs"),
    )
    cfg = new_thread_config("engineer-texas")

    graph.invoke({"raw_request": "Engineer, Texas"}, config=cfg)
    snapshot = graph.get_state(cfg)
    assert len(snapshot.interrupts) == 1
    questions = snapshot.interrupts[0].value["questions"]
    assert len(questions) == 2
    assert any("kind of engineer" in q.lower() and "software" in q.lower() for q in questions)
    assert any("statewide" in q.lower() or "specific city" in q.lower() for q in questions)

    # User answers only the specialism ("Backend Software Engineer") without clarifying statewide vs city.
    # Because state_scope was already asked in round 1, assess must NOT ask it again.
    resumed = graph.invoke(Command(resume="Backend Software Engineer"), config=cfg)
    assert graph.get_state(cfg).interrupts == ()
    assert resumed["clarify_rounds"] == 1
    assert resumed["request"].role == "Backend Software Engineer"
    assert resumed["request"].location == "Texas"
    assert resumed["request"].location_scope == "state"
    assert resumed["request"].country == "us"
    assert resumed["search_plan"].distance is None
    assert any("statewide search" in a for a in resumed["assumptions"])
    assert len(resumed["relevant_postings"]) == 20


def test_pause_resume_missing_country_and_qa_history(tmp_path: Path) -> None:
    def source_factory() -> RunSources:
        cfg = ScoutConfig(max_api_calls=3, adzuna_max_calls_per_run=3)
        az = AdzunaClient(
            "id",
            "key",
            config=cfg,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    json={"count": 100, "results": _make_adzuna_results("us", 21)},
                )
            ),
        )
        js = JSearchClient(
            "jkey",
            config=cfg,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"status": "OK", "data": {"jobs": []}})
            ),
        )
        return RunSources(adzuna=az, jsearch=js)

    graph = build_graph(
        llm=FakeScoutLLM(),
        source_factory=source_factory,
        config=ScoutConfig(output_dir=tmp_path / "outputs"),
    )
    cfg = new_thread_config("pause-resume-thread")

    paused = graph.invoke({"raw_request": "Data Analyst in Springfield"}, config=cfg)
    snapshot = graph.get_state(cfg)
    assert len(snapshot.interrupts) == 1
    assert "country" in snapshot.interrupts[0].value["questions"][0].lower()
    assert paused.get("request") is None

    resumed = graph.invoke(Command(resume="country=us"), config=cfg)
    assert resumed["request"].country == "us"
    assert resumed["clarify_rounds"] == 1
    assert len(resumed["qa_history"]) == 1
    assert resumed["qa_history"][0].answer == "country=us"
    assert len(resumed["relevant_postings"]) == 21


def test_vague_answer_twice_proceeds_with_assumptions_when_usable(tmp_path: Path) -> None:
    responses = [
        AssessmentOutput(
            role="Engineer",
            location=None,
            country=None,
            needs_clarification=True,
            questions=[],
        ),
        AssessmentOutput(
            role="Data Analyst",
            location="Texas",
            location_scope="state",
            country="us",
            needs_clarification=True,
            questions=[],
        ),
        AssessmentOutput(
            role="Data Analyst",
            location="Texas",
            location_scope="state",
            country="us",
            needs_clarification=False,
            questions=[],
        ),
    ]
    idx = 0

    def assess_seq(_: str) -> AssessmentOutput:
        nonlocal idx
        item = responses[min(idx, len(responses) - 1)]
        idx += 1
        return item

    def source_factory() -> RunSources:
        cfg = ScoutConfig(max_api_calls=3, adzuna_max_calls_per_run=3)
        return RunSources(
            adzuna=AdzunaClient(
                "id",
                "key",
                config=cfg,
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(
                        200,
                        json={"count": 40, "results": _make_adzuna_results("az", 20)},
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

    graph = build_graph(
        llm=FakeScoutLLM(assess_fn=assess_seq),
        source_factory=source_factory,
        config=ScoutConfig(output_dir=tmp_path / "outputs"),
    )
    thread_cfg = new_thread_config("vague-usable-2-rounds")

    graph.invoke({"raw_request": "Need an Engineer"}, config=thread_cfg)
    q1 = graph.get_state(thread_cfg).interrupts[0].value["questions"]
    assert len(q1) == 2

    graph.invoke(Command(resume="Data Analyst in Texas"), config=thread_cfg)
    q2 = graph.get_state(thread_cfg).interrupts[0].value["questions"]
    assert len(q2) == 1
    assert "statewide" in q2[0].lower()

    final_state = graph.invoke(Command(resume="not sure"), config=thread_cfg)
    assert final_state["clarify_rounds"] == 2
    assert len(final_state["qa_history"]) == 2
    assert any("statewide search" in a for a in final_state["assumptions"])
    assert len(final_state["relevant_postings"]) == 20


def test_vague_answer_twice_ends_when_role_or_location_unusable() -> None:
    responses = [
        AssessmentOutput(role=None, location="Bengaluru", country="in"),
        AssessmentOutput(role=None, location=None, country=None),
        AssessmentOutput(role=None, location=None, country=None),
    ]
    idx = 0

    def always_unusable(_: str) -> AssessmentOutput:
        nonlocal idx
        item = responses[min(idx, len(responses) - 1)]
        idx += 1
        return item

    graph = build_graph(
        llm=FakeScoutLLM(assess_fn=always_unusable),
        source_factory=lambda: RunSources(),
    )
    thread_cfg = new_thread_config("vague-unusable")

    graph.invoke({"raw_request": "help me hire in Bengaluru"}, config=thread_cfg)
    assert len(graph.get_state(thread_cfg).interrupts) == 1

    graph.invoke(Command(resume="someone good"), config=thread_cfg)
    assert len(graph.get_state(thread_cfg).interrupts) == 1

    final_state = graph.invoke(Command(resume="anywhere"), config=thread_cfg)
    assert final_state["clarify_rounds"] == 2
    assert final_state["request"] is None
    assert "still missing or unusable" in final_state["stop_reason"]
    assert final_state["brief"].startswith("Stopping after clarification")
    assert all(not entry.startswith("search:") for entry in final_state["audit_log"])


def test_broaden_runs_all_three_attempts_single_query_each_within_caps(
    tmp_path: Path,
) -> None:
    az_queries: list[str] = []
    js_queries: list[str] = []

    def source_factory() -> RunSources:
        def az_handler(request: httpx.Request) -> httpx.Response:
            az_queries.append(request.url.params["what"])
            count = 636 if len(az_queries) == 1 else 9999
            return httpx.Response(
                200,
                json={"count": count, "results": _make_adzuna_results(f"az{len(az_queries)}", 2)},
            )

        def js_handler(request: httpx.Request) -> httpx.Response:
            js_queries.append(request.url.params["query"])
            call_num = len(js_queries)
            has_cursor = "cursor" in request.url.params
            cursor = None if has_cursor else f"next_{call_num}"
            data_obj: dict[str, object] = {
                "jobs": _make_jsearch_results(f"js{call_num}", 2),
            }
            if cursor is not None:
                data_obj["cursor"] = cursor
            return httpx.Response(200, json={"status": "OK", "data": data_obj})

        cfg = ScoutConfig(
            max_api_calls=3,
            adzuna_max_calls_per_run=3,
            jsearch_max_pages_per_search=2,
            jsearch_max_credits_per_run=5,
        )
        return RunSources(
            adzuna=AdzunaClient("id", "key", config=cfg, transport=httpx.MockTransport(az_handler)),
            jsearch=JSearchClient("jkey", config=cfg, transport=httpx.MockTransport(js_handler)),
        )

    graph = build_graph(
        llm=FakeScoutLLM(),
        source_factory=source_factory,
        config=ScoutConfig(output_dir=tmp_path / "outputs"),
    )
    final_state = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config=new_thread_config("broaden-cap"),
    )

    assert final_state["broaden_attempts"] == 2
    assert final_state["search_attempts"] == 3
    # Attempt 0: 1 query, Attempt 1: 1 variant query, Attempt 2: 1 primary query in India
    assert az_queries == ["Data Analyst", "Business Data Analyst", "Data Analyst"]
    # JSearch pages: 2 + 2 + 1 = 5 credits total across 3 attempts
    assert js_queries == [
        "Data Analyst in Bangalore",
        "Data Analyst in Bangalore",
        "Business Data Analyst in Bangalore",
        "Business Data Analyst in Bangalore",
        "Data Analyst in India",
    ]
    assert final_state["total_matches"] == 636
    assert final_state["errors"] == []
    assert not any(a.startswith("Skipped ") for a in final_state["assumptions"])
    assert final_state["search_plan"].stage == "broaden_location"
    assert final_state["search_plan"].distance is None
    assert final_state["search_plan"].max_days_old == 90


def test_reached_cap_is_one_note_not_error_and_skips_source(tmp_path: Path) -> None:
    az_calls = 0
    js_calls = 0

    def source_factory() -> RunSources:
        def az_handler(request: httpx.Request) -> httpx.Response:
            nonlocal az_calls
            az_calls += 1
            return httpx.Response(
                200,
                json={"count": 120, "results": _make_adzuna_results(f"az{az_calls}", 2)},
            )

        def js_handler(request: httpx.Request) -> httpx.Response:
            nonlocal js_calls
            js_calls += 1
            return httpx.Response(
                200,
                json={"status": "OK", "data": {"jobs": _make_jsearch_results(f"js{js_calls}", 2)}},
            )

        # Low caps so caps are reached before attempt 2/3 finishes
        cfg = ScoutConfig(
            max_api_calls=1,
            adzuna_max_calls_per_run=1,
            jsearch_max_pages_per_search=2,
            jsearch_max_credits_per_run=1,
        )
        return RunSources(
            adzuna=AdzunaClient("id", "key", config=cfg, transport=httpx.MockTransport(az_handler)),
            jsearch=JSearchClient("jkey", config=cfg, transport=httpx.MockTransport(js_handler)),
        )

    cfg = ScoutConfig(
        adzuna_max_calls_per_run=1,
        jsearch_max_pages_per_search=2,
        jsearch_max_credits_per_run=1,
        output_dir=tmp_path / "outputs",
    )
    graph = build_graph(llm=FakeScoutLLM(), source_factory=source_factory, config=cfg)
    final_state = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config=new_thread_config("cap-note-only"),
    )

    assert az_calls == 1
    assert js_calls == 1
    assert final_state["errors"] == []
    az_skip_notes = [a for a in final_state["assumptions"] if a.startswith("Skipped adzuna: ")]
    js_skip_notes = [a for a in final_state["assumptions"] if a.startswith("Skipped jsearch: ")]
    assert len(az_skip_notes) == 1
    assert len(js_skip_notes) == 1
    assert len(final_state["relevant_postings"]) == 4


def test_one_source_failing_does_not_stop_run(tmp_path: Path) -> None:
    def source_factory() -> RunSources:
        cfg = ScoutConfig(max_api_calls=3, adzuna_max_calls_per_run=3, max_retries=0)
        return RunSources(
            adzuna=AdzunaClient(
                "id",
                "key",
                config=cfg,
                transport=httpx.MockTransport(lambda _: httpx.Response(500, json={"error": "down"})),
            ),
            jsearch=JSearchClient(
                "jkey",
                config=cfg,
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(
                        200,
                        json={"status": "OK", "data": {"jobs": _make_jsearch_results("js", 20)}},
                    )
                ),
            ),
        )

    graph = build_graph(
        llm=FakeScoutLLM(),
        source_factory=source_factory,
        config=ScoutConfig(output_dir=tmp_path / "outputs"),
    )
    final_state = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config=new_thread_config("one-source-fails"),
    )

    assert len(final_state["relevant_postings"]) == 20
    assert final_state["total_matches"] is None
    assert any("AdzunaServerError" in err for err in final_state["errors"])
    assert final_state["market_brief"] is not None
    assert "Scout analysed 20 relevant Data Analyst posting(s)" in final_state["brief"]


def test_both_sources_failing_finishes_cleanly_with_errors(tmp_path: Path) -> None:
    def source_factory() -> RunSources:
        cfg = ScoutConfig(max_api_calls=3, adzuna_max_calls_per_run=3, max_retries=0)
        return RunSources(
            adzuna=AdzunaClient(
                "id",
                "key",
                config=cfg,
                transport=httpx.MockTransport(lambda _: httpx.Response(401, json={})),
            ),
            jsearch=JSearchClient(
                "jkey",
                config=cfg,
                transport=httpx.MockTransport(lambda _: httpx.Response(401, json={})),
            ),
        )

    graph = build_graph(
        llm=FakeScoutLLM(),
        source_factory=source_factory,
        config=ScoutConfig(output_dir=tmp_path / "outputs"),
    )
    final_state = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config=new_thread_config("both-fail"),
    )

    assert final_state["relevant_postings"] == []
    assert any("AdzunaAuthError" in err for err in final_state["errors"])
    assert any("JSearchAuthError" in err for err in final_state["errors"])
    assert final_state["market_brief"] is not None
    assert "No relevant postings were found" in final_state["brief"]


def test_llm_failures_and_invalid_tool_calls_never_crash(tmp_path: Path) -> None:
    def failing_assess(_: str) -> AssessmentOutput:
        raise RuntimeError("Gemini unavailable")

    assess_fail_graph = build_graph(
        llm=FakeScoutLLM(assess_fn=failing_assess),
        source_factory=lambda: RunSources(),
    )
    stopped = assess_fail_graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config=new_thread_config("llm-assess-fail"),
    )
    assert "LLM failure" in stopped["stop_reason"]
    assert any("assess LLM failure" in e for e in stopped["errors"])

    def invalid_tools(_: str) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "bad_1",
                    "name": "search_jobs",
                    "args": {
                        "source": "adzuna",
                        "query": "Data Analyst Business Analyst",
                        "country": "in",
                        "location": "Bangalore",
                        "max_days_old": 30,
                    },
                }
            ],
        )

    def failing_relevance(_: str):
        raise TimeoutError("Gemini timed out")

    def source_factory() -> RunSources:
        cfg = ScoutConfig(max_api_calls=3, adzuna_max_calls_per_run=3)
        return RunSources(
            adzuna=AdzunaClient(
                "id",
                "key",
                config=cfg,
                transport=httpx.MockTransport(
                    lambda _: httpx.Response(
                        200,
                        json={"count": 20, "results": _make_adzuna_results("az", 20)},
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

    fallback_graph = build_graph(
        llm=FakeScoutLLM(tool_calls_fn=invalid_tools, relevance_fn=failing_relevance),
        source_factory=source_factory,
        config=ScoutConfig(output_dir=tmp_path / "outputs"),
    )
    res = fallback_graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config=new_thread_config("tool-filter-fallback"),
    )

    assert len(res["relevant_postings"]) == 20
    assert any("invalid tool arguments" in a for a in res["assumptions"])
    assert any("title keyword matching" in a for a in res["assumptions"])
    assert any("filter LLM failure" in e for e in res["errors"])


def test_country_scope_omits_distance_in_initial_plan(tmp_path: Path) -> None:
    seen_az_params: list[dict[str, str]] = []

    def source_factory() -> RunSources:
        def az_handler(request: httpx.Request) -> httpx.Response:
            seen_az_params.append(dict(request.url.params))
            return httpx.Response(
                200,
                json={"count": 25, "results": _make_adzuna_results("az", 20)},
            )

        cfg = ScoutConfig(max_api_calls=3, adzuna_max_calls_per_run=3)
        return RunSources(
            adzuna=AdzunaClient("id", "key", config=cfg, transport=httpx.MockTransport(az_handler)),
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

    graph = build_graph(
        llm=FakeScoutLLM(),
        source_factory=source_factory,
        config=ScoutConfig(output_dir=tmp_path / "outputs"),
    )
    res = graph.invoke(
        {"raw_request": "Data Analyst in India"},
        config=new_thread_config("country-scope"),
    )

    assert res["request"].location_scope == "country"
    assert res["search_plan"].distance is None
    assert "distance" not in seen_az_params[0]


def test_create_live_run_sources_uses_replace_preserving_custom_config(
    monkeypatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ADZUNA_APP_ID", "az-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "az-key")
    monkeypatch.setenv("JSEARCH_API_KEY", "js-key")
    monkeypatch.setenv("ADZUNA_ALREADY_USED", "7")

    custom = ScoutConfig(
        request_timeout_seconds=42.0,
        adzuna_max_calls_per_run=3,
        usage_ledger_path=tmp_path / "ledger.json",
    )
    sources = create_live_run_sources(custom)
    try:
        assert sources.adzuna is not None
        assert sources.jsearch is not None
        assert sources.adzuna._config.request_timeout_seconds == 42.0
        assert sources.adzuna._config.max_api_calls == 3
        assert sources.adzuna._config.adzuna_already_used == 7
        assert sources.jsearch._config.request_timeout_seconds == 42.0
    finally:
        sources.close()


def test_broaden_stops_only_when_both_sources_fail_on_latest_attempt(tmp_path: Path) -> None:
    attempt_calls = 0

    def source_factory() -> RunSources:
        def az_handler(_: httpx.Request) -> httpx.Response:
            nonlocal attempt_calls
            attempt_calls += 1
            if attempt_calls == 1:
                return httpx.Response(
                    200,
                    json={"count": 50, "results": _make_adzuna_results("az1", 2)},
                )
            return httpx.Response(500, json={"error": "down"})

        def js_handler(_: httpx.Request) -> httpx.Response:
            if attempt_calls == 1:
                return httpx.Response(200, json={"status": "OK", "data": {"jobs": []}})
            return httpx.Response(502, json={"error": "down"})

        cfg = ScoutConfig(max_api_calls=3, adzuna_max_calls_per_run=3, max_retries=0)
        return RunSources(
            adzuna=AdzunaClient("id", "key", config=cfg, transport=httpx.MockTransport(az_handler)),
            jsearch=JSearchClient("jkey", config=cfg, transport=httpx.MockTransport(js_handler)),
        )

    graph = build_graph(
        llm=FakeScoutLLM(),
        source_factory=source_factory,
        config=ScoutConfig(output_dir=tmp_path / "outputs"),
    )
    res = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config=new_thread_config("both-fail-latest"),
    )

    # Attempt 1 succeeded (<20) -> broadened once; Attempt 2 failed on BOTH sources -> stopped broadening
    assert res["search_attempts"] == 2
    assert res["broaden_attempts"] == 1
    assert res["last_search_both_failed"] is True
    assert len(res["relevant_postings"]) == 2

