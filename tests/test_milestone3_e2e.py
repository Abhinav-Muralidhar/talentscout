"""Milestone 3 end-to-end graph tests: 200+ postings Send, Groq fallback, template."""

import json
from pathlib import Path

import httpx
from pydantic import BaseModel

from scout.config import ScoutConfig
from scout.graph import build_graph, new_thread_config
from scout.nodes.search import RunSources
from scout.schemas import MarketBrief, SkillBatchOutput
from scout.services.adzuna import AdzunaClient
from scout.services.jsearch import JSearchClient
from scout.services.llm import FakeScoutLLM, FallbackScoutLLM, GroqScoutLLM


def test_over_200_postings_send_fanout_truncation_and_failed_batch(tmp_path: Path) -> None:
    # 220 JSearch full-description postings + 20 Adzuna 500-char snippets = 240 postings
    jsearch_jobs = []
    for i in range(220):
        desc = (
            ("Python SQL Tableau PowerBI " + ("detailed work " * 450))
            if i < 5
            else "Data Analyst role requiring Python, SQL, and Excel dashboards for product teams."
        )
        jsearch_jobs.append(
            {
                "job_id": f"js_{i}",
                "job_title": "Data Analyst",
                "employer_name": f"Company {i}",
                "job_publisher": "LinkedIn",
                "job_location": "Bengaluru, Karnataka",
                "job_description": desc,
                "job_apply_link": f"https://example.com/js_{i}",
                "job_posted_at_datetime_utc": "2026-12-10T00:00:00Z",
            }
        )

    adzuna_jobs = [
        {
            "id": f"az_{i}",
            "title": "Data Analyst",
            "company": {"display_name": f"AzCo {i}"},
            "location": {"display_name": "Bengaluru"},
            "description": "Python SQL " + ("a" * 489),
            "redirect_url": f"https://adzuna.in/az_{i}",
            "created": "2026-12-10T00:00:00Z",
            "salary_min": 900000 + i * 50000,
            "salary_max": 1200000 + i * 50000,
            "salary_is_predicted": "0",
        }
        for i in range(20)
    ]
    assert all(len(j["description"]) == 500 for j in adzuna_jobs)

    batch_calls = 0
    base_fake = FakeScoutLLM()

    def skills_with_one_failure(prompt: str) -> SkillBatchOutput:
        nonlocal batch_calls
        batch_calls += 1
        if batch_calls == 3:
            raise RuntimeError("Error code: 413 - tokens per minute limit exceeded")
        return base_fake.with_structured_output(SkillBatchOutput).invoke(prompt)

    llm = FakeScoutLLM(skills_fn=skills_with_one_failure)

    def source_factory() -> RunSources:
        cfg = ScoutConfig(max_api_calls=3, adzuna_max_calls_per_run=3)
        az = AdzunaClient(
            "id",
            "key",
            config=cfg,
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"count": 400, "results": adzuna_jobs})
            ),
        )
        js = JSearchClient(
            "jkey",
            config=cfg,
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "status": "OK",
                        "data": {"jobs": [] if "cursor" in req.url.params else jsearch_jobs},
                    },
                )
            ),
        )
        return RunSources(adzuna=az, jsearch=js)

    cfg = ScoutConfig(output_dir=tmp_path / "outputs", skill_batch_size=10, skill_max_concurrency=3)
    graph = build_graph(llm=llm, source_factory=source_factory, config=cfg)

    final_state = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config=new_thread_config("send-240", max_concurrency=3),
    )

    brief: MarketBrief = final_state["market_brief"]
    assert brief.relevant_count == 240
    # 220 full descriptions split into 22 batches of 10; 1 batch failed -> 210 analysed
    assert len(final_state["skill_batches"]) == 21
    assert final_state["failed_skill_batches"] == [2] or len(final_state["failed_skill_batches"]) == 1
    assert brief.run_notes.full_descriptions_analysed == 210
    assert brief.run_notes.snippet_only_excluded == 20
    assert brief.run_notes.truncated_descriptions == 5
    assert brief.run_notes.failed_skill_batches == 1
    assert brief.salary.sample_size == 20
    assert brief.salary.currency == "INR"
    assert brief.demand_confidence == "High"
    assert brief.skills_confidence == "High"
    assert brief.salary_confidence == "Medium"
    assert brief.top_skills[0].posting_count <= 210
    assert any("Truncated 5 job description(s) to 6000" in a for a in brief.run_notes.assumptions)
    assert any("Excluded 20 snippet-only" in a for a in brief.run_notes.assumptions)
    assert Path(final_state["output_paths"]["json"]).exists()
    assert Path(final_state["output_paths"]["markdown"]).exists()


def test_groq_fallback_with_json_schema_and_double_failure_template(tmp_path: Path) -> None:
    # 1. Verify GroqScoutLLM passes method="json_schema" for openai/gpt-oss-120b
    seen_methods: list[str] = []

    class _FakeChatGroq:
        def with_structured_output(self, schema: type[BaseModel], **kwargs: object):
            seen_methods.append(str(kwargs.get("method")))
            return FakeScoutLLM().with_structured_output(schema)

        def bind_tools(self, tools):
            return FakeScoutLLM().bind_tools(tools)

    groq_wrapper = GroqScoutLLM(_FakeChatGroq())  # type: ignore[arg-type]

    class _FailingPrimary:
        def with_structured_output(self, schema: type[BaseModel]):
            class _Fail:
                def invoke(self, _):
                    raise RuntimeError("Error code: 413 - tokens per minute exceeded")

            return _Fail()

        def bind_tools(self, tools):
            class _Fail:
                def invoke(self, _):
                    raise TimeoutError("Gemini timed out")

            return _Fail()

    fallback_llm = FallbackScoutLLM(
        primary=_FailingPrimary(),
        primary_name="gemini-3.5-flash-lite",
        fallback=groq_wrapper,
        fallback_name="openai/gpt-oss-120b",
    )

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
                        "count": 50,
                        "results": [
                            {
                                "id": f"az_{i}",
                                "title": "Data Analyst",
                                "company": {"display_name": f"Co {i}"},
                                "location": {"display_name": "Bengaluru"},
                                "description": "Python SQL " + ("a" * 489),
                                "salary_min": 800000,
                                "salary_is_predicted": "0",
                                "created": "2026-12-10T00:00:00Z",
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
                lambda _: httpx.Response(200, json={"status": "OK", "data": {"jobs": []}})
            ),
        )
        return RunSources(adzuna=az, jsearch=js)

    cfg = ScoutConfig(output_dir=tmp_path / "outputs")
    graph = build_graph(llm=fallback_llm, source_factory=source_factory, config=cfg)
    groq_result = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore"},
        config=new_thread_config("groq-fallback"),
    )

    assert "json_schema" in seen_methods
    assert groq_result["market_brief"].run_notes.models_used == ["openai/gpt-oss-120b"]

    # 2. Verify both Gemini and Groq failing on brief falls back to template & saves JSON + MD
    base_fake = FakeScoutLLM()

    class _BothFailNarrativeLLM:
        def with_structured_output(self, schema: type[BaseModel]):
            if schema.__name__ == "NarrativeDraft":
                return _FailingPrimary().with_structured_output(schema)
            return base_fake.with_structured_output(schema)

        def bind_tools(self, tools):
            return base_fake.bind_tools(tools)

    both_fail_llm = FallbackScoutLLM(
        primary=_BothFailNarrativeLLM(),
        primary_name="gemini-3.5-flash-lite",
        fallback=_FailingPrimary(),
        fallback_name="openai/gpt-oss-120b",
    )
    graph_both_fail = build_graph(
        llm=both_fail_llm,
        source_factory=source_factory,
        config=cfg,
    )
    template_result = graph_both_fail.invoke(
        {
            "raw_request": "Data Analyst, Bangalore",
            "assumptions": ["Duplicate note", "Duplicate note"],
        },
        config=new_thread_config("both-llms-fail"),
    )

    brief: MarketBrief = template_result["market_brief"]
    assert "Scout analysed 20 relevant Data Analyst posting(s) in Bangalore" in brief.executive_summary
    assert "template" in brief.run_notes.models_used
    assert "gemini-3.5-flash-lite" in brief.run_notes.models_used
    assert brief.run_notes.assumptions.count("Duplicate note") == 1
    assert brief.run_notes.postings_analysed == 20
    assert brief.recommendations.recommended_title == "Data Analyst"
    assert brief.recommendations.salary_band is not None
    assert len(brief.insights) <= 5

    json_path = Path(template_result["output_paths"]["json"])
    md_path = Path(template_result["output_paths"]["markdown"])
    assert json_path.exists()
    assert md_path.exists()
    loaded_json = MarketBrief.model_validate(json.loads(json_path.read_text(encoding="utf-8")))
    assert loaded_json.outlook_proxy_disclaimer == "Demand-only proxy with no talent supply data."
    assert "## Run Notes" in md_path.read_text(encoding="utf-8")
