"""Intake node normalizing the initial user request."""

from typing import Any

from scout.state import GraphState


def intake_node(state: GraphState) -> dict[str, Any]:
    """Normalize raw_request and initialize Milestone 2 graph tracking fields."""
    raw_request = (state.get("raw_request") or "").strip()
    return {
        "raw_request": raw_request,
        "using_saved_data": bool(state.get("using_saved_data")),
        "request": None,
        "resolved_fields": {},
        "questions": [],
        "clarify_rounds": state.get("clarify_rounds") or 0,
        "search_plan": None,
        "search_attempts": state.get("search_attempts") or 0,
        "broaden_attempts": state.get("broaden_attempts") or 0,
        "last_search_both_failed": False,
        "total_matches": None,
        "relevant_postings": [],
        "analysis_metrics": None,
        "market_brief": None,
        "output_paths": None,
        "stop_reason": None,
        "analysis_summary": None,
        "brief": None,
        "audit_log": [f"intake: captured raw_request ({len(raw_request)} chars)"],
    }
