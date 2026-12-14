"""Typed LangGraph state definition and deterministic state reducers."""

import operator
from typing import Annotated, Any, TypedDict

from scout.schemas import (
    ClarificationTurn,
    HiringRequest,
    JobPosting,
    MarketBrief,
    SearchPlan,
    SkillBatchResult,
)


def merge_postings_by_id(
    existing: list[JobPosting],
    incoming: list[JobPosting],
) -> list[JobPosting]:
    """Merge postings by (source, id), preserving order and updating matches."""
    merged: dict[tuple[str, str], JobPosting] = {
        (posting.source, posting.id): posting for posting in existing
    }
    for posting in incoming:
        merged[(posting.source, posting.id)] = posting
    return list(merged.values())


class GraphState(TypedDict):
    """Shared state passed across Talent Market Scout graph nodes."""

    raw_request: str
    using_saved_data: bool
    request: HiringRequest | None
    resolved_fields: dict[str, Any]
    questions: list[str]
    answers: Annotated[list[str], operator.add]
    qa_history: Annotated[list[ClarificationTurn], operator.add]
    clarify_rounds: int
    search_plan: SearchPlan | None
    search_attempts: int
    broaden_attempts: int
    last_search_both_failed: bool
    total_matches: int | None
    postings: Annotated[list[JobPosting], merge_postings_by_id]
    relevant_postings: list[JobPosting]
    skill_batches: Annotated[list[SkillBatchResult], operator.add]
    failed_skill_batches: Annotated[list[int], operator.add]
    models_used: Annotated[list[str], operator.add]
    analysis_metrics: dict[str, Any] | None
    market_brief: MarketBrief | None
    output_paths: dict[str, str] | None
    stop_reason: str | None
    analysis_summary: str | None
    brief: str | None
    audit_log: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    assumptions: Annotated[list[str], operator.add]
