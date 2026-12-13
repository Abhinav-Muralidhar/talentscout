"""Skill extraction fan-out (Send API) and batch worker node."""

import json
from typing import Any, TypedDict

from langgraph.types import Send

from scout.config import ScoutConfig
from scout.domain.skills import (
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
from scout.services.llm import ScoutLLM
from scout.state import GraphState


class SkillBatchInput(TypedDict):
    """Input payload dispatched to each extract_skills_batch Send worker."""

    batch_index: int
    total_batches: int
    postings: list[JobPosting]


def make_fan_out_skills(config: ScoutConfig):
    """Build conditional edge fanning out full descriptions via LangGraph Send."""

    def fan_out_skills(state: GraphState) -> list[Send] | str:
        relevant = state.get("relevant_postings") or []
        eligible = [p for p in relevant if is_full_description(p, config)]
        if not eligible:
            return "analyse"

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
                },
            )
            for idx, chunk in enumerate(chunks)
        ]

    return fan_out_skills


def make_extract_skills_batch_node(llm: ScoutLLM, config: ScoutConfig):
    """Build worker node extracting skills grounded in full job descriptions."""

    def extract_skills_batch_node(worker_state: SkillBatchInput) -> dict[str, Any]:
        batch_index = worker_state["batch_index"]
        postings = worker_state["postings"]

        truncated_count = 0
        prompt_items: list[dict[str, str]] = []
        text_by_key: dict[tuple[str, str], str] = {}

        for posting in postings:
            capped_desc, was_truncated = truncate_description(
                posting.description,
                config.max_description_chars_for_llm,
            )
            if was_truncated:
                truncated_count += 1
            text_by_key[(posting.source, posting.id)] = f"{posting.title}\n{capped_desc}"
            prompt_items.append(
                {
                    "source": posting.source,
                    "id": posting.id,
                    "title": posting.title,
                    "description": capped_desc,
                }
            )

        prompt = (
            "Extract technical and domain skills explicitly mentioned in each posting's "
            "title or description. Only return skills that literally appear in the text; "
            "never invent or assume unstated skills.\n"
            f"POSTINGS_JSON: {json.dumps(prompt_items, ensure_ascii=False)}"
        )

        try:
            structured_llm = llm.with_structured_output(SkillBatchOutput)
            batch_output: SkillBatchOutput = structured_llm.invoke(prompt)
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

        model_used = (
            getattr(llm, "last_model_used", None)
            or getattr(llm, "model_name", None)
            or "unknown"
        )

        returned_by_key = {
            (item.source, item.id): item.skills for item in batch_output.items
        }
        verified_items: list[PostingSkills] = []
        for posting in postings:
            key = (posting.source, posting.id)
            raw_skills = returned_by_key.get(key, [])
            verified_skills = filter_and_normalize_posting_skills(
                raw_skills,
                text_by_key[key],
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
            full_descriptions_analysed=len(postings),
            truncated_count=truncated_count,
            model_used=str(model_used),
        )
        return {
            "skill_batches": [result],
            "models_used": [str(model_used)] if model_used else [],
            "audit_log": [
                f"extract_skills_batch {batch_index}: processed {len(postings)} posting(s) "
                f"(truncated={truncated_count})"
            ],
        }

    return extract_skills_batch_node
