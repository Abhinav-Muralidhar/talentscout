"""Minimal Streamlit UI for Talent Market Scout built on the existing graph."""

from collections.abc import Callable, MutableMapping
import json
from pathlib import Path
import re
import sys
from typing import Any
from uuid import uuid4

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command
import streamlit as st
from streamlit.runtime.scriptrunner import get_script_run_ctx

from scout.cli import create_saved_jobs_sources
from scout.config import ScoutConfig
from scout.domain.reporting import render_market_brief_markdown
from scout.graph import _ALLOWED_MSGPACK_MODULES, build_graph, new_thread_config
from scout.schemas import MarketBrief
from scout.services.llm import ScoutLLM, create_live_llm

load_dotenv()


def _create_checkpointer() -> MemorySaver:
    serde = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK_MODULES)
    return MemorySaver(serde=serde)


def ensure_session_state(session_state: MutableMapping[str, Any]) -> None:
    """Initialize required Streamlit session_state keys without resetting active runs."""
    if "use_saved_data" not in session_state:
        session_state["use_saved_data"] = True
    if "scout_checkpointer" not in session_state:
        session_state["scout_checkpointer"] = _create_checkpointer()
    if "scout_graph" not in session_state:
        session_state["scout_graph"] = None
    if "scout_thread_id" not in session_state:
        session_state["scout_thread_id"] = None
    if "awaiting_answer" not in session_state:
        session_state["awaiting_answer"] = False
    if "pending_questions" not in session_state:
        session_state["pending_questions"] = []
    if "clarify_round" not in session_state:
        session_state["clarify_round"] = 0
    if "last_result" not in session_state:
        session_state["last_result"] = None
    if "ui_error" not in session_state:
        session_state["ui_error"] = None


def build_ui_graph(
    *,
    config: ScoutConfig,
    saved_jobs: bool,
    checkpointer: MemorySaver,
    llm: ScoutLLM | None = None,
) -> Any:
    """Compile the existing StateGraph wired with saved-jobs or live sources."""
    resolved_llm = llm if llm is not None else create_live_llm(config)
    source_factory = (lambda: create_saved_jobs_sources(config)) if saved_jobs else None
    return build_graph(
        llm=resolved_llm,
        source_factory=source_factory,
        config=config,
        checkpointer=checkpointer,
    )


def _sync_after_invoke(
    graph: Any,
    run_config: dict[str, Any],
    result: dict[str, Any],
    session_state: MutableMapping[str, Any],
) -> None:
    snapshot = graph.get_state(run_config)
    if snapshot.interrupts:
        payload = snapshot.interrupts[0].value
        session_state["awaiting_answer"] = True
        session_state["pending_questions"] = list(payload.get("questions") or [])
        session_state["clarify_round"] = int(payload.get("round") or 1)
        session_state["last_result"] = None
    else:
        session_state["awaiting_answer"] = False
        session_state["pending_questions"] = []
        session_state["last_result"] = result


def start_scout_run(
    raw_request: str,
    session_state: MutableMapping[str, Any],
    *,
    config: ScoutConfig | None = None,
    graph_builder: Callable[..., Any] | None = None,
) -> None:
    """Start a fresh graph run once; guards against launching while paused."""
    ensure_session_state(session_state)
    cleaned = raw_request.strip()
    if not cleaned:
        session_state["ui_error"] = "Please enter a hiring request."
        return
    if session_state.get("awaiting_answer"):
        session_state["ui_error"] = (
            "Please answer the pending clarification question(s) or reset first."
        )
        return

    cfg = config or ScoutConfig()
    saved_jobs = bool(session_state.get("use_saved_data", True))
    if saved_jobs:
        probe_dir = Path(cfg.probe_cache_dir)
        has_probe = (probe_dir / "adzuna_raw.json").exists() or (
            probe_dir / "jsearch_raw.json"
        ).exists()
        if not has_probe:
            session_state["ui_error"] = (
                f"No saved probe files found in '{probe_dir}'. "
                "Run `python scripts/probe_sources.py` first or uncheck 'Use saved data'."
            )
            return

    session_state["ui_error"] = None
    builder = graph_builder or build_ui_graph
    try:
        graph = builder(
            config=cfg,
            saved_jobs=saved_jobs,
            checkpointer=session_state["scout_checkpointer"],
        )
    except Exception as exc:
        session_state["ui_error"] = f"{type(exc).__name__}: {exc}"
        return

    thread_id = uuid4().hex
    session_state["scout_graph"] = graph
    session_state["scout_thread_id"] = thread_id

    initial_input: dict[str, Any] = {
        "raw_request": cleaned,
        "using_saved_data": saved_jobs,
    }
    if saved_jobs:
        initial_input["assumptions"] = [
            "Data source: saved probe files (.cache/probe/) — not live API data."
        ]

    run_config = new_thread_config(
        thread_id, max_concurrency=cfg.skill_max_concurrency
    )
    try:
        result = graph.invoke(initial_input, config=run_config)
        _sync_after_invoke(graph, run_config, result, session_state)
    except Exception as exc:
        session_state["awaiting_answer"] = False
        session_state["pending_questions"] = []
        session_state["ui_error"] = f"{type(exc).__name__}: {exc}"


def resume_scout_run(
    answer: str,
    session_state: MutableMapping[str, Any],
    *,
    config: ScoutConfig | None = None,
) -> None:
    """Resume the paused graph using the existing graph and thread_id in session_state."""
    ensure_session_state(session_state)
    graph = session_state.get("scout_graph")
    thread_id = session_state.get("scout_thread_id")
    if graph is None or not thread_id or not session_state.get("awaiting_answer"):
        session_state["ui_error"] = "No active clarification session to resume."
        return

    cfg = config or ScoutConfig()
    session_state["ui_error"] = None
    run_config = new_thread_config(
        str(thread_id), max_concurrency=cfg.skill_max_concurrency
    )
    try:
        result = graph.invoke(Command(resume=answer.strip()), config=run_config)
        _sync_after_invoke(graph, run_config, result, session_state)
    except Exception as exc:
        session_state["ui_error"] = f"{type(exc).__name__}: {exc}"


def reset_scout_session(session_state: MutableMapping[str, Any]) -> None:
    """Clear current run state while keeping checkpointer and preferences."""
    session_state["scout_graph"] = None
    session_state["scout_thread_id"] = None
    session_state["awaiting_answer"] = False
    session_state["pending_questions"] = []
    session_state["clarify_round"] = 0
    session_state["last_result"] = None
    session_state["ui_error"] = None


def extract_brief_outputs(
    result: dict[str, Any],
) -> tuple[str, str, str]:
    """Return (markdown_text, json_text, download_filename) from graph result."""
    market_brief: MarketBrief | None = result.get("market_brief")
    if market_brief is not None:
        md_text = render_market_brief_markdown(market_brief)
        json_text = market_brief.model_dump_json(indent=2)
        raw_role = (
            market_brief.request.role
            if market_brief.request and market_brief.request.role
            else "market"
        )
        role_slug = re.sub(r"[^a-z0-9]+", "_", raw_role.lower()).strip("_") or "market"
        return md_text, json_text, f"{role_slug}_brief.json"

    fallback_msg = str(result.get("brief") or result.get("stop_reason") or "")
    json_payload = {
        "brief": fallback_msg,
        "stop_reason": result.get("stop_reason"),
        "errors": list(result.get("errors") or []),
        "assumptions": list(result.get("assumptions") or []),
    }
    return fallback_msg, json.dumps(json_payload, indent=2), "scout_result.json"


def render_app() -> None:
    """Render the minimal Streamlit Talent Market Scout interface."""
    st.set_page_config(page_title="Talent Market Scout", layout="centered")
    st.title("Talent Market Scout")

    ensure_session_state(st.session_state)

    st.checkbox(
        "Use saved data",
        key="use_saved_data",
        disabled=bool(st.session_state["awaiting_answer"]),
        help="Read saved .cache/probe/ files instead of spending Adzuna/JSearch API calls.",
    )

    with st.form("scout_request_form", clear_on_submit=False):
        raw_request = st.text_input(
            "Hiring request",
            placeholder="e.g. Data Analyst, Bangalore or Senior Java Developer, remote",
            key="request_input",
        )
        submitted = st.form_submit_button(
            "Run Scout",
            disabled=bool(st.session_state["awaiting_answer"]),
        )

    if submitted:
        start_scout_run(raw_request, st.session_state)
        if not st.session_state.get("ui_error"):
            st.rerun()

    if st.session_state.get("ui_error"):
        st.error(st.session_state["ui_error"])

    if st.session_state["awaiting_answer"]:
        st.subheader(
            f"Clarification needed (round {st.session_state['clarify_round']})"
        )
        for idx, question in enumerate(st.session_state["pending_questions"], start=1):
            st.markdown(f"{idx}. {question}")

        with st.form("scout_clarify_form", clear_on_submit=True):
            answer = st.text_input(
                "Your answer",
                key="clarify_answer_input",
            )
            col_submit, col_reset = st.columns([3, 1])
            answered = col_submit.form_submit_button("Submit Answer")
            cancelled = col_reset.form_submit_button("Reset")

        if cancelled:
            reset_scout_session(st.session_state)
            st.rerun()
        elif answered:
            resume_scout_run(answer, st.session_state)
            st.rerun()

    result = st.session_state.get("last_result")
    if result:
        if result.get("using_saved_data"):
            st.info("Data mode: SAVED PROBE DATA (.cache/probe/) — not live API results")

        md_text, json_text, filename = extract_brief_outputs(result)
        st.download_button(
            label="Download JSON",
            data=json_text,
            file_name=filename,
            mime="application/json",
            key="download_brief_json",
        )
        st.markdown(md_text)


if __name__ == "__main__" or get_script_run_ctx() is not None:
    render_app()
