"""Filter node performing cross-source dedupe and batched title relevance check."""

import json
import logging
import re
from typing import Any

from scout.domain.dedupe import dedupe_postings
from scout.schemas import HiringRequest, JobPosting, SearchPlan, TitleRelevanceBatch
from scout.services.llm import ScoutLLM, read_llm_call_metadata
from scout.state import GraphState

logger = logging.getLogger(__name__)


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
        "intermediate",
        "graduate",
        "trainee",
        "fresher",
        "apprentice",
        "i",
        "ii",
        "iii",
    }
)
_SENIORITY_TIERS: dict[str, int] = {
    "intern": 0,
    "internship": 0,
    "trainee": 0,
    "apprentice": 0,
    "entry": 1,
    "graduate": 1,
    "fresher": 1,
    "junior": 1,
    "jr": 1,
    "associate": 1,
    "mid": 2,
    "intermediate": 2,
    "senior": 3,
    "sr": 3,
    "lead": 3,
    "staff": 3,
    "principal": 3,
}


def seniority_tiers_in_text(text: str) -> set[int]:
    """Return explicit seniority tier IDs found in text; empty if no level is stated."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {_SENIORITY_TIERS[tok] for tok in tokens if tok in _SENIORITY_TIERS}


def is_seniority_compatible(title: str, requested_seniority: str | None) -> bool:
    """Reject clearly mismatched levels, but keep titles that state no seniority level."""
    if not requested_seniority or not requested_seniority.strip():
        return True
    req_tiers = seniority_tiers_in_text(requested_seniority)
    if not req_tiers:
        return True
    title_tiers = seniority_tiers_in_text(title)
    if not title_tiers:
        return True
    return bool(req_tiers & title_tiers)


def _core_tokens(phrase: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", phrase.lower())
    core = [tok for tok in tokens if tok not in _SENIORITY_WORDS]
    return core or tokens


def matches_role_or_variant(
    title: str,
    phrases: list[str],
    seniority: str | None = None,
) -> bool:
    """Fallback matcher: match role/variant core tokens and reject mismatched seniority."""
    if not is_seniority_compatible(title, seniority):
        return False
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
        if matches_role_or_variant(posting.title, phrases, seniority=request.seniority)
    ]


def _invoke_relevance_batch(
    structured_llm: Any,
    postings: list[JobPosting],
    request: HiringRequest,
) -> dict[tuple[str, str], bool]:
    """Prompt the LLM with short per-batch keys (p1, p2...) and map verdicts back."""
    key_to_posting: dict[str, JobPosting] = {}
    titles_payload: list[dict[str, str]] = []
    for idx, posting in enumerate(postings, start=1):
        short_key = f"p{idx}"
        key_to_posting[short_key] = posting
        titles_payload.append({"key": short_key, "title": posting.title})

    seniority_rule = (
        f"Reject titles that state a clearly mismatched seniority level relative to SENIORITY ({request.seniority}), "
        "but keep matching levels and titles that state no seniority level.\n"
        if request.seniority
        else "Accept seniority modifiers within the same role family.\n"
    )
    prompt = (
        "Evaluate whether each job title belongs to the SAME role family as TARGET_ROLE "
        "(not merely related roles or adjacent functions).\n"
        "Accept domain or tool modifiers within the same role family; "
        "reject adjacent roles from a different role family.\n"
        f"{seniority_rule}"
        "Return one decision for every input key (p1, p2, ...) using its exact key.\n"
        f"TARGET_ROLE: {request.role}\n"
        f"SENIORITY: {request.seniority or 'any'}\n"
        f"TITLES_JSON: {json.dumps(titles_payload)}"
    )

    batch: TitleRelevanceBatch = structured_llm.invoke(prompt)
    verdicts_by_pid: dict[tuple[str, str], bool] = {}
    for decision in batch.decisions:
        matched = key_to_posting.get(decision.key)
        if matched is None:
            continue
        pid = (matched.source, matched.id)
        if pid not in verdicts_by_pid:
            verdicts_by_pid[pid] = bool(decision.relevant)
    return verdicts_by_pid


def _per_source_counts_summary(
    deduped: list[JobPosting],
    relevant: list[JobPosting],
) -> str:
    accepted_by_source: dict[str, int] = {}
    rejected_by_source: dict[str, int] = {}
    relevant_set = {(p.source, p.id) for p in relevant}
    for posting in deduped:
        accepted_by_source.setdefault(posting.source, 0)
        rejected_by_source.setdefault(posting.source, 0)
        if (posting.source, posting.id) in relevant_set:
            accepted_by_source[posting.source] += 1
        else:
            rejected_by_source[posting.source] += 1
    return ", ".join(
        f"{src}(accepted={accepted_by_source[src]}, rejected={rejected_by_source[src]})"
        for src in sorted(accepted_by_source)
    )


def make_filter_node(llm: ScoutLLM):
    """Build the filter node: dedupe, batched LLM relevance with short keys, and retry."""

    def filter_node(state: GraphState) -> dict[str, Any]:
        request = state["request"]
        assert request is not None
        search_plan = state.get("search_plan")

        deduped = dedupe_postings(state.get("postings") or [])
        if not deduped:
            return {
                "relevant_postings": [],
                "audit_log": ["filter: 0 deduped postings -> 0 relevant"],
            }

        phrases = [request.role]
        if search_plan is not None:
            phrases.extend(search_plan.title_variants)

        new_errors: list[str] = []
        new_assumptions: list[str] = []
        new_models: list[str] = []
        missing_fallback_count = 0

        try:
            structured_llm = llm.with_structured_output(TitleRelevanceBatch)
            verdicts_by_pid = _invoke_relevance_batch(structured_llm, deduped, request)
            used_model, fallback_note = read_llm_call_metadata(llm, "filter")
            if used_model:
                new_models.append(used_model)
            if fallback_note:
                new_assumptions.append(fallback_note)

            missing_first = [
                p for p in deduped if (p.source, p.id) not in verdicts_by_pid
            ]
            if missing_first:
                try:
                    retry_verdicts = _invoke_relevance_batch(
                        structured_llm, missing_first, request
                    )
                    retry_model, retry_fallback = read_llm_call_metadata(
                        llm, "filter retry"
                    )
                    if retry_model:
                        new_models.append(retry_model)
                    if retry_fallback:
                        new_assumptions.append(retry_fallback)
                    verdicts_by_pid.update(retry_verdicts)
                except Exception as retry_exc:
                    new_errors.append(
                        f"filter retry failed: {type(retry_exc).__name__}"
                    )

            relevant: list[JobPosting] = []
            for posting in deduped:
                pid = (posting.source, posting.id)
                if pid in verdicts_by_pid:
                    if verdicts_by_pid[pid] and is_seniority_compatible(
                        posting.title, request.seniority
                    ):
                        relevant.append(posting)
                else:
                    missing_fallback_count += 1
                    if matches_role_or_variant(
                        posting.title, phrases, seniority=request.seniority
                    ):
                        relevant.append(posting)

            if missing_fallback_count > 0:
                new_assumptions.append(
                    f"Filter relevance omitted verdict for {missing_fallback_count} posting(s) "
                    "after 1 retry; applied title keyword fallback."
                )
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
                search_plan,
            )
            missing_fallback_count = len(deduped)

        per_source_summary = _per_source_counts_summary(deduped, relevant)
        logger.info(
            "filter per-source counts: %s; missing_verdict_fallback=%d",
            per_source_summary,
            missing_fallback_count,
        )

        return {
            "relevant_postings": relevant,
            "errors": new_errors,
            "assumptions": new_assumptions,
            "models_used": new_models,
            "audit_log": [
                f"filter: {len(deduped)} deduped -> {len(relevant)} relevant "
                f"[{per_source_summary}] (missing_verdict_fallback={missing_fallback_count})"
            ],
        }

    return filter_node
