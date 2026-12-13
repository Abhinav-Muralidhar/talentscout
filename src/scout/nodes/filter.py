"""Filter node performing cross-source dedupe and batched title relevance check."""

import json
import re
from typing import Any

from scout.domain.dedupe import dedupe_postings
from scout.schemas import HiringRequest, JobPosting, SearchPlan, TitleRelevanceBatch
from scout.services.llm import ScoutLLM
from scout.state import GraphState


def _keyword_relevant_postings(
    postings: list[JobPosting],
    request: HiringRequest,
    plan: SearchPlan | None,
) -> list[JobPosting]:
    """Deterministic keyword fallback when batched LLM relevance fails."""
    phrases = [request.role]
    if plan is not None:
        phrases.extend(plan.title_variants)
    tokens = {
        tok
        for phrase in phrases
        for tok in re.findall(r"[a-z0-9]+", phrase.lower())
        if len(tok) > 2
    }
    if not tokens:
        return list(postings)
    return [
        posting
        for posting in postings
        if any(tok in posting.title.lower() for tok in tokens)
    ]


def make_filter_node(llm: ScoutLLM):
    """Build the filter node: dedupe, then one batched LLM relevance check."""

    def filter_node(state: GraphState) -> dict[str, Any]:
        request = state["request"]
        assert request is not None

        deduped = dedupe_postings(state.get("postings") or [])
        if not deduped:
            return {
                "relevant_postings": [],
                "audit_log": ["filter: 0 deduped postings -> 0 relevant"],
            }

        titles_payload = [
            {"source": posting.source, "id": posting.id, "title": posting.title}
            for posting in deduped
        ]
        prompt = (
            "Evaluate whether each job title is relevant to the target hiring request.\n"
            f"TARGET_ROLE: {request.role}\n"
            f"SENIORITY: {request.seniority or 'any'}\n"
            f"TITLES_JSON: {json.dumps(titles_payload)}"
        )

        new_errors: list[str] = []
        new_assumptions: list[str] = []
        new_models: list[str] = []

        try:
            structured_llm = llm.with_structured_output(TitleRelevanceBatch)
            batch: TitleRelevanceBatch = structured_llm.invoke(prompt)
            used_model = (
                getattr(llm, "last_model_used", None)
                or getattr(llm, "model_name", None)
                or ""
            )
            if used_model:
                new_models.append(str(used_model))
            relevant_keys = {
                (decision.source, decision.id)
                for decision in batch.decisions
                if decision.relevant
            }
            relevant = [
                posting
                for posting in deduped
                if (posting.source, posting.id) in relevant_keys
            ]
        except Exception as exc:
            new_errors.append(
                f"filter LLM failure: {type(exc).__name__}: {exc}"
            )
            new_assumptions.append(
                "LLM title relevance check failed; fell back to title keyword matching."
            )
            relevant = _keyword_relevant_postings(
                deduped,
                request,
                state.get("search_plan"),
            )

        return {
            "relevant_postings": relevant,
            "errors": new_errors,
            "assumptions": new_assumptions,
            "models_used": new_models,
            "audit_log": [
                f"filter: {len(deduped)} deduped -> {len(relevant)} relevant"
            ],
        }

    return filter_node
