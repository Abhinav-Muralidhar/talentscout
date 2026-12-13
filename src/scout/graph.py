"""LangGraph StateGraph assembly for Talent Market Scout."""

from collections.abc import Callable
import os
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout.config import ScoutConfig
from scout.nodes.ask_user import ask_user_node
from scout.nodes.assess import make_assess_node
from scout.nodes.broaden import make_broaden_node
from scout.nodes.filter import make_filter_node
from scout.nodes.intake import intake_node
from scout.nodes.plan import make_plan_node
from scout.nodes.search import RunSources, make_search_node
from scout.nodes.stubs import analyse_stub_node, brief_stub_node
from scout.services.adzuna import AdzunaClient
from scout.services.cache import FileCache
from scout.services.jsearch import JSearchClient
from scout.services.llm import ScoutLLM
from scout.services.usage import UsageLedger
from scout.state import GraphState


def create_live_run_sources(config: ScoutConfig) -> RunSources:
    """Create fresh Adzuna and JSearch clients for a single graph run."""
    run_config = ScoutConfig(
        request_timeout_seconds=config.request_timeout_seconds,
        max_retries=config.max_retries,
        max_timeout_retries=config.max_timeout_retries,
        backoff_base_seconds=config.backoff_base_seconds,
        backoff_max_seconds=config.backoff_max_seconds,
        default_search_radius_km=config.default_search_radius_km,
        results_per_page=config.results_per_page,
        max_pages_per_query=config.max_pages_per_query,
        max_api_calls=config.adzuna_max_calls_per_run,
        adzuna_max_calls_per_run=config.adzuna_max_calls_per_run,
        adzuna_monthly_limit=config.adzuna_monthly_limit,
        adzuna_per_minute_limit=config.adzuna_per_minute_limit,
        adzuna_already_used=int(
            os.getenv("ADZUNA_ALREADY_USED", str(config.adzuna_already_used)) or "0"
        ),
        jsearch_max_pages_per_search=config.jsearch_max_pages_per_search,
        jsearch_max_credits_per_run=config.jsearch_max_credits_per_run,
        jsearch_monthly_limit=config.jsearch_monthly_limit,
        cache_dir=config.cache_dir,
        jsearch_cache_dir=config.jsearch_cache_dir,
        probe_cache_dir=config.probe_cache_dir,
        usage_ledger_path=config.usage_ledger_path,
        cache_ttl_seconds=config.cache_ttl_seconds,
        source_order=config.source_order,
    )
    ledger = UsageLedger(run_config.usage_ledger_path)

    adzuna_id = os.getenv("ADZUNA_APP_ID", "").strip()
    adzuna_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    adzuna_client = (
        AdzunaClient(
            app_id=adzuna_id,
            app_key=adzuna_key,
            config=run_config,
            cache=FileCache(run_config.cache_dir, ttl_seconds=run_config.cache_ttl_seconds),
            usage_ledger=ledger,
        )
        if adzuna_id and adzuna_key
        else None
    )

    jsearch_key = os.getenv("JSEARCH_API_KEY", "").strip()
    jsearch_client = (
        JSearchClient(
            api_key=jsearch_key,
            config=run_config,
            cache=FileCache(
                run_config.jsearch_cache_dir,
                ttl_seconds=run_config.cache_ttl_seconds,
            ),
            usage_ledger=ledger,
        )
        if jsearch_key
        else None
    )

    return RunSources(adzuna=adzuna_client, jsearch=jsearch_client)


def build_graph(
    *,
    llm: ScoutLLM,
    source_factory: Callable[[], RunSources] | None = None,
    config: ScoutConfig | None = None,
    checkpointer: MemorySaver | None = None,
):
    """Build and compile the Talent Market Scout StateGraph."""
    cfg = config or ScoutConfig()
    factory = source_factory or (lambda: create_live_run_sources(cfg))
    if checkpointer is not None:
        saver = checkpointer
    else:
        serde = JsonPlusSerializer(
            allowed_msgpack_modules=[
                ("scout.schemas", "HiringRequest"),
                ("scout.schemas", "JobPosting"),
                ("scout.schemas", "SearchPlan"),
                ("scout.schemas", "ClarificationTurn"),
            ]
        )
        saver = MemorySaver(serde=serde)
    active_sources: dict[str, RunSources] = {}

    def _thread_id(runnable_config: RunnableConfig | None) -> str:
        configurable = (runnable_config or {}).get("configurable") or {}
        return str(configurable.get("thread_id") or "default")

    def _get_run_sources(thread_id: str) -> RunSources:
        if thread_id not in active_sources:
            active_sources[thread_id] = factory()
        return active_sources[thread_id]

    def _intake_wrapper(
        state: GraphState,
        runnable_config: RunnableConfig | None = None,
    ):
        tid = _thread_id(runnable_config)
        old = active_sources.pop(tid, None)
        if old is not None:
            old.close()
        return intake_node(state)

    def _brief_wrapper(
        state: GraphState,
        runnable_config: RunnableConfig | None = None,
    ):
        try:
            return brief_stub_node(state)
        finally:
            tid = _thread_id(runnable_config)
            old = active_sources.pop(tid, None)
            if old is not None:
                old.close()

    def _route_after_assess(state: GraphState) -> str:
        if state.get("stop_reason"):
            return END
        if state.get("questions"):
            return "ask_user"
        if state.get("request") is not None:
            return "plan"
        return END

    def _route_after_filter(state: GraphState) -> str:
        relevant = state.get("relevant_postings") or []
        broaden_attempts = state.get("broaden_attempts") or 0
        if len(relevant) >= cfg.min_relevant_postings:
            return "analyse"
        if broaden_attempts >= cfg.max_broaden_attempts:
            return "analyse"
        if not (state.get("postings") or []) and len(state.get("errors") or []) >= 2:
            return "analyse"
        return "broaden"

    builder = StateGraph(GraphState)
    builder.add_node("intake", _intake_wrapper)
    builder.add_node("assess", make_assess_node(llm, cfg))
    builder.add_node("ask_user", ask_user_node)
    builder.add_node("plan", make_plan_node(cfg))
    builder.add_node("search", make_search_node(llm, _get_run_sources, cfg))
    builder.add_node("filter", make_filter_node(llm))
    builder.add_node("broaden", make_broaden_node(llm, cfg))
    builder.add_node("analyse", analyse_stub_node)
    builder.add_node("brief", _brief_wrapper)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "assess")
    builder.add_conditional_edges(
        "assess",
        _route_after_assess,
        {"ask_user": "ask_user", "plan": "plan", END: END},
    )
    builder.add_edge("ask_user", "assess")
    builder.add_edge("plan", "search")
    builder.add_edge("search", "filter")
    builder.add_conditional_edges(
        "filter",
        _route_after_filter,
        {"broaden": "broaden", "analyse": "analyse"},
    )
    builder.add_edge("broaden", "search")
    builder.add_edge("analyse", "brief")
    builder.add_edge("brief", END)

    return builder.compile(checkpointer=saver)


def new_thread_config(thread_id: str | None = None) -> dict[str, dict[str, str]]:
    """Build a LangGraph RunnableConfig with a unique thread_id."""
    return {"configurable": {"thread_id": thread_id or uuid4().hex}}
