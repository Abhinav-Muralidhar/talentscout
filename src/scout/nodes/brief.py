"""Brief node generating LLM insight text, code validation, and JSON/MD export."""

from collections.abc import Callable
from datetime import datetime, timezone
import json
import re
from typing import Any

from langchain_core.runnables import RunnableConfig

from scout.config import ScoutConfig
from scout.domain.reporting import (
    build_executive_summary,
    build_market_brief_model,
    build_template_insights,
    dedupe_preserve_order,
    save_market_brief,
    validate_insights,
)
from scout.schemas import NarrativeDraft, RunNotes
from scout.services.llm import ScoutLLM, read_llm_call_metadata
from scout.state import GraphState


def _safe_stem(role: str | None, thread_id: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (role or "scout").lower()).strip("_") or "scout"
    tid = re.sub(r"[^a-z0-9]+", "_", thread_id.lower()).strip("_") or "run"
    return f"{slug}_{tid[:16]}"


def make_brief_node(
    llm: ScoutLLM,
    scout_config: ScoutConfig,
    clock: Callable[[], datetime] | None = None,
):
    """Build brief node validating metric citations/numbers and writing JSON + MD."""

    def brief_node(
        state: GraphState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        stop_reason = state.get("stop_reason")
        analysis = state.get("analysis_metrics")
        if stop_reason and analysis is None:
            return {
                "brief": state.get("brief") or f"Stopped: {stop_reason}",
                "audit_log": ["brief: skipped MarketBrief due to early stop"],
            }

        assert analysis is not None
        request = state.get("request")
        metric_registry = analysis.get("metric_registry") or {}

        sal = analysis["salary"]
        salary_for_prompt = dict(sal)
        if int(sal.get("sample_size") or 0) < 5:
            salary_for_prompt["median"] = None
            salary_for_prompt["p25"] = None
            salary_for_prompt["p75"] = None
            salary_for_prompt["thin_pay_data"] = True

        prompt_metrics = {
            "request": request.model_dump() if request else None,
            "relevant_count": analysis["relevant_count"],
            "total_matches": analysis["total_matches"],
            "outlook_label": analysis["outlook_label"],
            "outlook_reason": analysis["outlook_reason"],
            "top_skills": analysis["top_skills"][:5],
            "top_employers": analysis["top_employers"][:5],
            "recency": analysis["recency"],
            "salary": salary_for_prompt,
            "metric_registry": {
                k: {
                    "value": v["value"],
                    "n": v["n"],
                    "confidence": v["confidence"],
                    "allowed_numbers": v.get("allowed_numbers", []),
                }
                for k, v in metric_registry.items()
            },
        }
        stale_days = int((analysis.get("recency") or {}).get("stale_days") or 21)
        prompt = (
            "Write up to 5 concise market insights covering demand, pay, skills, "
            "employers, and recency (only for categories present in metric_registry).\n"
            "Rules:\n"
            "- Every insight must cite a metric_key from metric_registry.\n"
            "- Any number in your insight text must exactly match allowed_numbers for that metric_key.\n"
            '- Format money as "<CURRENCY> <AMOUNT>" with commas and no decimals (e.g., "INR 825,000").\n'
            '- If salary.sample_size < 5, state that pay data is too thin and do NOT cite or headline a median.\n'
            '- When citing tied skills, write "each appear in X%" rather than "share a X% posting rate".\n'
            f'- For recency, write "older than {stale_days} days" explicitly; never write "stale days" or "stale days threshold".\n'
            "- Never invent numbers, percentages, or claims about talent supply.\n"
            f"METRICS_JSON: {json.dumps(prompt_metrics, ensure_ascii=False)}"
        )

        new_errors: list[str] = []
        new_assumptions: list[str] = []
        new_models: list[str] = []
        rejected_keys: list[str] = []

        if not metric_registry:
            insights = []
        else:
            try:
                structured_llm = llm.with_structured_output(NarrativeDraft)
                narrative: NarrativeDraft = structured_llm.invoke(prompt)
                used_model, fallback_note = read_llm_call_metadata(llm, "brief")
                if used_model:
                    new_models.append(used_model)
                if fallback_note:
                    new_assumptions.append(fallback_note)
                insights, rejected_keys = validate_insights(
                    narrative.insights,
                    analysis,
                    request,
                )
            except Exception as exc:
                new_errors.append(f"brief LLM failure: {type(exc).__name__}: {exc}")
                new_models.append("template")
                insights = build_template_insights(analysis, request)

        executive_summary = build_executive_summary(analysis, request)
        outlook_reason = str(analysis["outlook_reason"])

        all_models = dedupe_preserve_order(
            [*(state.get("models_used") or []), *new_models]
        )
        all_assumptions = dedupe_preserve_order(
            [*(state.get("assumptions") or []), *new_assumptions]
        )
        all_errors = dedupe_preserve_order([*(state.get("errors") or []), *new_errors])

        run_notes = RunNotes(
            qa_history=list(state.get("qa_history") or []),
            postings_collected=int(analysis.get("postings_collected") or 0),
            postings_deduped=int(analysis.get("postings_deduped") or 0),
            postings_analysed=int(analysis.get("relevant_count") or 0),
            full_descriptions_analysed=int(analysis.get("full_descriptions_analysed") or 0),
            snippet_only_excluded=int(analysis.get("snippet_only_excluded") or 0),
            missing_skill_postings=int(analysis.get("missing_skill_postings") or 0),
            missing_skill_posting_ids=list(analysis.get("missing_skill_posting_ids") or []),
            failed_skill_batches=int(analysis.get("failed_skill_batches") or 0),
            truncated_descriptions=int(analysis.get("truncated_descriptions") or 0),
            assumptions=all_assumptions,
            models_used=all_models,
            errors=all_errors,
        )

        now_dt = clock() if clock is not None else datetime.now(timezone.utc)
        brief_model = build_market_brief_model(
            request=request,
            analysis=analysis,
            outlook_reason=outlook_reason,
            executive_summary=executive_summary,
            insights=insights,
            rejected_keys=rejected_keys,
            run_notes=run_notes,
            generated_at=now_dt.isoformat(),
        )

        configurable = (config or {}).get("configurable") or {}
        thread_id = str(configurable.get("thread_id") or "default")
        stem = _safe_stem(request.role if request else None, thread_id)
        output_paths = save_market_brief(brief_model, scout_config.output_dir, stem)

        return {
            "market_brief": brief_model,
            "output_paths": output_paths,
            "brief": executive_summary,
            "models_used": new_models,
            "assumptions": new_assumptions,
            "errors": new_errors,
            "audit_log": [
                f"brief: generated MarketBrief ({len(insights)} insights, "
                f"rejected={len(rejected_keys)}) -> {output_paths['json']}"
            ],
        }

    return brief_node
