"""Skill extraction fan-out (Send API) and batch worker node."""

import json
from typing import Any, TypedDict

from langgraph.types import Send

from scout.config import ScoutConfig
from scout.domain.skills import (
    build_excluded_role_terms,
    filter_and_normalize_posting_skills,
    is_full_description,
    truncate_description,
)
from scout.schemas import (
    JobPosting,
    PostingSkills,
    SkillBatchOutput,
    SkillBatchResult,
)
from scout.services.llm import ScoutLLM, read_llm_call_metadata
from scout.state import GraphState


class SkillBatchInput(TypedDict):
    """Input payload dispatched to each extract_skills_batch Send worker."""

    batch_index: int
    total_batches: int
    postings: list[JobPosting]
    excluded_skills: list[str]


def make_fan_out_skills(config: ScoutConfig):
    """Build conditional edge fanning out full descriptions via LangGraph Send."""

    def fan_out_skills(state: GraphState) -> list[Send] | str:
        relevant = state.get("relevant_postings") or []
        eligible = [p for p in relevant if is_full_description(p, config)]
        if not eligible:
            return "analyse"

        request = state.get("request")
        search_plan = state.get("search_plan")
        excluded_phrases: list[str] = []
        if request and request.role:
            excluded_phrases.append(request.role)
        if search_plan and search_plan.title_variants:
            excluded_phrases.extend(search_plan.title_variants)

        batch_size = max(1, config.skill_batch_size)
        chunks = [
            eligible[idx : idx + batch_size]
            for idx in range(0, len(eligible), batch_size)
        ]
        total_batches = len(chunks)
        return [
            Send(
                "extract_skills_batch",
                {
                    "batch_index": idx,
                    "total_batches": total_batches,
                    "postings": chunk,
                    "excluded_skills": excluded_phrases,
                },
            )
            for idx, chunk in enumerate(chunks)
        ]

    return fan_out_skills


def _invoke_skill_batch(
    structured_llm: Any,
    postings: list[JobPosting],
    capped_desc_by_pid: dict[tuple[str, str], str],
) -> dict[tuple[str, str], list[str]]:
    """Prompt the LLM with short per-batch keys (p1, p2...) and map items back."""
    key_to_posting: dict[str, JobPosting] = {}
    prompt_items: list[dict[str, str]] = []
    for idx, posting in enumerate(postings, start=1):
        short_key = f"p{idx}"
        key_to_posting[short_key] = posting
        prompt_items.append(
            {
                "key": short_key,
                "title": posting.title,
                "description": capped_desc_by_pid[(posting.source, posting.id)],
            }
        )

    prompt = (
        "Extract technical and domain skills explicitly mentioned in each posting's "
        "title or description. Only return skills that literally appear in the text; "
        "never invent or assume unstated skills, and do not extract the job title itself as a skill. "
        "Return one entry for every input key (p1, p2, ...) using its exact key.\n"
        f"POSTINGS_JSON: {json.dumps(prompt_items, ensure_ascii=False)}"
    )

    batch_output: SkillBatchOutput = structured_llm.invoke(prompt)
    returned_by_pid: dict[tuple[str, str], list[str]] = {}
    for item in batch_output.items:
        matched = key_to_posting.get(item.key)
        if matched is None:
            continue
        pid = (matched.source, matched.id)
        if pid not in returned_by_pid:
            returned_by_pid[pid] = list(item.skills)
    return returned_by_pid


def make_extract_skills_batch_node(llm: ScoutLLM, config: ScoutConfig):
    """Build worker node extracting skills grounded in full job descriptions."""

    def extract_skills_batch_node(worker_state: SkillBatchInput) -> dict[str, Any]:
        batch_index = worker_state["batch_index"]
        postings = worker_state["postings"]
        excluded_terms = build_excluded_role_terms(
            title_variants=worker_state.get("excluded_skills") or ()
        )

        truncated_count = 0
        capped_desc_by_pid: dict[tuple[str, str], str] = {}
        text_by_pid: dict[tuple[str, str], str] = {}

        for posting in postings:
            capped_desc, was_truncated = truncate_description(
                posting.description,
                config.max_description_chars_for_llm,
            )
            if was_truncated:
                truncated_count += 1
            pid = (posting.source, posting.id)
            capped_desc_by_pid[pid] = capped_desc
            text_by_pid[pid] = f"{posting.title}\n{capped_desc}"

        structured_llm = llm.with_structured_output(SkillBatchOutput)
        try:
            returned_by_pid = _invoke_skill_batch(
                structured_llm, postings, capped_desc_by_pid
            )
        except Exception as exc:
            return {
                "failed_skill_batches": [batch_index],
                "errors": [
                    f"skill batch {batch_index} failed: {type(exc).__name__}: {exc}"
                ],
                "audit_log": [
                    f"extract_skills_batch {batch_index}: failed ({type(exc).__name__})"
                ],
            }

        models_used: list[str] = []
        new_assumptions: list[str] = []
        primary_model, fallback_note = read_llm_call_metadata(
            llm, f"extract_skills_batch {batch_index}"
        )
        if primary_model:
            models_used.append(primary_model)
        if fallback_note:
            new_assumptions.append(fallback_note)

        missing_first = [
            p for p in postings if (p.source, p.id) not in returned_by_pid
        ]
        retry_errors: list[str] = []
        if missing_first:
            try:
                retry_returned = _invoke_skill_batch(
                    structured_llm, missing_first, capped_desc_by_pid
                )
                returned_by_pid.update(retry_returned)
                retry_model, retry_fallback = read_llm_call_metadata(
                    llm, f"extract_skills_batch {batch_index} retry"
                )
                if retry_model and retry_model not in models_used:
                    models_used.append(retry_model)
                if retry_fallback:
                    new_assumptions.append(retry_fallback)
            except Exception as exc:
                retry_errors.append(
                    f"skill batch {batch_index} retry failed: {type(exc).__name__}: {exc}"
                )

        verified_items: list[PostingSkills] = []
        missing_ids: list[str] = []
        for posting in postings:
            pid = (posting.source, posting.id)
            if pid not in returned_by_pid:
                missing_ids.append(f"{posting.source}:{posting.id}")
                continue
            verified_skills = filter_and_normalize_posting_skills(
                returned_by_pid[pid],
                text_by_pid[pid],
                excluded_terms=excluded_terms,
            )
            verified_items.append(
                PostingSkills(
                    source=posting.source,
                    id=posting.id,
                    skills=verified_skills,
                )
            )

        result = SkillBatchResult(
            batch_index=batch_index,
            posting_skills=verified_items,
            missing_postings=missing_ids,
            full_descriptions_analysed=len(verified_items),
            truncated_count=truncated_count,
            model_used=str(primary_model or "unknown"),
        )
        return {
            "skill_batches": [result],
            "models_used": models_used,
            "assumptions": new_assumptions,
            "errors": retry_errors,
            "audit_log": [
                f"extract_skills_batch {batch_index}: processed {len(verified_items)}/{len(postings)} posting(s) "
                f"(retried={len(missing_first)}, missing={len(missing_ids)}, truncated={truncated_count})"
            ],
        }

    return extract_skills_batch_node
