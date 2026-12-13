"""Typed LangGraph state definition and deterministic state reducers."""

import operator
from typing import Annotated, TypedDict

from scout.schemas import HiringRequest, JobPosting


def merge_postings_by_id(
    existing: list[JobPosting],
    incoming: list[JobPosting],
) -> list[JobPosting]:
    """Merge postings by ID, preserving order and updating existing entries."""
    merged: dict[str, JobPosting] = {posting.id: posting for posting in existing}
    for posting in incoming:
        merged[posting.id] = posting
    return list(merged.values())


class GraphState(TypedDict):
    """Shared state passed across Talent Market Scout graph nodes."""

    request: HiringRequest
    postings: Annotated[list[JobPosting], merge_postings_by_id]
    audit_log: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    assumptions: Annotated[list[str], operator.add]
