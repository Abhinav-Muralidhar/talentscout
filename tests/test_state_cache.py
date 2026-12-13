"""Tests for credential-safe cache keys, TTL, and LangGraph state reducers."""

from pathlib import Path

from langgraph.graph import END, START, StateGraph

from scout.schemas import HiringRequest, JobPosting
from scout.services.cache import FileCache, build_cache_key
from scout.state import GraphState, merge_postings_by_id


def _posting(job_id: str, title: str = "Data Analyst", source: str = "adzuna") -> JobPosting:
    return JobPosting(
        id=job_id,
        source=source,
        title=title,
        location="Bengaluru",
        url=f"https://example.com/{job_id}",
        created_at="2026-12-01T00:00:00Z",
    )


def test_cache_key_excludes_credentials_and_respects_ttl(tmp_path: Path) -> None:
    key_a = build_cache_key(
        "https://api.adzuna.com/v1/api/jobs/in/search/1",
        {"app_id": "id_one", "app_key": "key_one", "what": "Data Analyst", "where": "Bengaluru"},
    )
    key_b = build_cache_key(
        "https://api.adzuna.com/v1/api/jobs/in/search/1",
        {"app_id": "id_two", "app_key": "key_two", "where": "Bengaluru", "what": "Data Analyst"},
    )
    assert key_a == key_b

    now = 1000.0
    cache = FileCache(tmp_path / "cache", ttl_seconds=60, clock=lambda: now)
    cache.set(key_a, {"count": 1, "results": []})
    assert cache.get(key_a) == {"count": 1, "results": []}

    now = 1061.0
    assert cache.get(key_a) is None


def test_corrupted_cache_file_is_cache_miss(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache = FileCache(cache_dir, ttl_seconds=60, clock=lambda: 1000.0)
    key = build_cache_key("https://example.com/endpoint", {"q": "analyst"})
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / f"{key}.json").write_text("{not valid json", encoding="utf-8")

    assert cache.get(key) is None


def test_merge_postings_by_source_and_id_preserves_order_and_updates() -> None:
    existing = [
        _posting("1", "Analyst v1", source="adzuna"),
        _posting("2", "BI Analyst", source="adzuna"),
    ]
    incoming = [
        _posting("1", "Analyst v2", source="adzuna"),
        _posting("1", "JSearch Analyst", source="jsearch"),
        _posting("3", "Product Analyst", source="adzuna"),
    ]

    merged = merge_postings_by_id(existing, incoming)
    assert [(p.source, p.id, p.title) for p in merged] == [
        ("adzuna", "1", "Analyst v2"),
        ("adzuna", "2", "BI Analyst"),
        ("jsearch", "1", "JSearch Analyst"),
        ("adzuna", "3", "Product Analyst"),
    ]


def test_langgraph_state_reducers_in_real_state_graph() -> None:
    def fetch_page_one(state: GraphState) -> dict[str, object]:
        return {
            "postings": [_posting("1", "Data Analyst"), _posting("2", "BI Analyst")],
            "audit_log": ["fetched_page_1"],
            "errors": [],
            "assumptions": ["assumed_annual_salary"],
        }

    def fetch_page_two(state: GraphState) -> dict[str, object]:
        return {
            "postings": [_posting("2", "BI Analyst Updated"), _posting("3", "SQL Analyst")],
            "audit_log": ["fetched_page_2"],
            "errors": ["partial_warning"],
            "assumptions": ["assumed_inr_currency"],
        }

    builder = StateGraph(GraphState)
    builder.add_node("page_one", fetch_page_one)
    builder.add_node("page_two", fetch_page_two)
    builder.add_edge(START, "page_one")
    builder.add_edge("page_one", "page_two")
    builder.add_edge("page_two", END)
    graph = builder.compile()

    initial_state: GraphState = {
        "request": HiringRequest(
            role="Data Analyst",
            country="in",
            location="Bengaluru",
            currency="INR",
        ),
        "postings": [],
        "audit_log": [],
        "errors": [],
        "assumptions": [],
    }
    final_state = graph.invoke(initial_state)

    assert [(p.id, p.title) for p in final_state["postings"]] == [
        ("1", "Data Analyst"),
        ("2", "BI Analyst Updated"),
        ("3", "SQL Analyst"),
    ]
    assert final_state["audit_log"] == ["fetched_page_1", "fetched_page_2"]
    assert final_state["errors"] == ["partial_warning"]
    assert final_state["assumptions"] == [
        "assumed_annual_salary",
        "assumed_inr_currency",
    ]
