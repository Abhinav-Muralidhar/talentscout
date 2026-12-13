"""Filter node performing cross-source dedupe and batched title relevance check."""

import json
import re
from typing import Any

from scout.domain.dedupe import dedupe_postings
from scout.schemas import HiringRequest, JobPosting, SearchPlan, TitleRelevanceBatch
from scout.services.llm import ScoutLLM
from scout.state import GraphState


_SENIORITY_WORDS: frozenset[str] = frozenset(
    {
        "junior",
        "jr",
        "senior",
        "sr",
        "lead",
        "principal",
        "staff",
        "associate",
        "intern",
        "internship",
        "entry",
        "level",
        "mid",
        "i",
        "ii",
        "iii",
    }
)


def _core_tokens(phrase: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", phrase.lower())
    core = [tok for tok in tokens if tok not in _SENIORITY_WORDS]
    return core or tokens


def matches_role_or_variant(
    title: str,
    phrases: list[str],
) -> bool:
    """Fallback matcher: require all core tokens of role or a planned variant."""
    title_tokens = set(re.findall(r"[a-z0-9]+", title.lower()))
    for phrase in phrases:
        core = _core_tokens(phrase)
        if core and all(tok in title_tokens for tok in core):
            return True
    return False


def _keyword_relevant_postings(
    postings: list[JobPosting],
    request: HiringRequest,
    plan: SearchPlan | None,
) -> list[JobPosting]:
    """Deterministic keyword fallback when batched LLM relevance fails."""
    phrases = [request.role]
    if plan is not None:
        phrases.extend(plan.title_variants)
    return [
        posting
        for posting in postings
        if matches_role_or_variant(posting.title, phrases)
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
            "Evaluate whether each job title belongs to the SAME role family as TARGET_ROLE "
            "(not merely related roles or adjacent functions).\n"
            "Accept seniority, domain, or tool modifiers within the same role family; "
            "reject adjacent roles from a different role family.\n"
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
