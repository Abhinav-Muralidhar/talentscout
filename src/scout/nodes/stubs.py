"""Milestone 2 placeholder nodes for analysis and brief generation."""

from typing import Any

from scout.state import GraphState


def analyse_stub_node(state: GraphState) -> dict[str, Any]:
    """Compute basic counts and stub analysis output for Milestone 2."""
    relevant = state.get("relevant_postings") or []
    all_postings = state.get("postings") or []
    total_matches = state.get("total_matches")
    summary = (
        f"Analysis stub: {len(relevant)} relevant postings from "
        f"{len(all_postings)} collected (total_matches={total_matches})."
    )
    return {
        "analysis_summary": summary,
        "audit_log": [
            f"analyse: stub summarized {len(relevant)} relevant / {len(all_postings)} collected"
        ],
    }


def brief_stub_node(state: GraphState) -> dict[str, Any]:
    """Produce a concise Milestone 2 stub brief from state and run notes."""
    stop_reason = state.get("stop_reason")
    if stop_reason:
        brief_text = f"Stopped: {stop_reason}"
    else:
        request = state.get("request")
        role = request.role if request else "Unknown role"
        location = request.location if request else "Unknown location"
        relevant_count = len(state.get("relevant_postings") or [])
        qa_count = len(state.get("qa_history") or [])
        brief_text = (
            f"Brief stub for {role} in {location}: "
            f"{relevant_count} relevant postings, {qa_count} clarification turn(s)."
        )
    return {
        "brief": brief_text,
        "audit_log": ["brief: stub generated final summary"],
    }
