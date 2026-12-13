"""Brief node generating grounded narrative, template fallback, and JSON/MD export."""

from collections.abc import Callable
from datetime import datetime, timezone
import json
import re
from typing import Any

from langchain_core.runnables import RunnableConfig

from scout.config import ScoutConfig
from scout.domain.reporting import (
    build_market_brief_model,
    build_template_narrative,
    dedupe_preserve_order,
    save_market_brief,
    validate_insights,
)
from scout.schemas import NarrativeDraft, RunNotes
from scout.services.llm import ScoutLLM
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
    """Build brief node validating metric citations and writing JSON + Markdown."""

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

        prompt_metrics = {
            "request": request.model_dump() if request else None,
            "relevant_count": analysis["relevant_count"],
            "total_matches": analysis["total_matches"],
            "outlook_label": analysis["outlook_label"],
            "outlook_is_default": analysis["outlook_is_default"],
            "outlook_proxy_disclaimer": analysis["outlook_proxy_disclaimer"],
            "demand_confidence": analysis["demand_confidence"],
            "skills_confidence": analysis["skills_confidence"],
            "salary_confidence": analysis["salary_confidence"],
            "top_skills": analysis["top_skills"][:5],
            "top_employers": analysis["top_employers"][:5],
            "recency": analysis["recency"],
            "salary": analysis["salary"],
            "metric_registry": {
                k: {
                    "value": v["value"],
                    "n": v["n"],
                    "confidence": v["confidence"],
                }
                for k, v in metric_registry.items()
            },
        }
        prompt = (
            "Write a concise market brief narrative using ONLY the provided METRICS_JSON.\n"
            "Rules:\n"
            "- outlook_reason: exactly one line explaining the pre-computed outlook_rating.\n"
            "- Every insight must cite a metric_key present in metric_registry.\n"
            "- Never invent numbers, percentages, or salary estimates.\n"
            "- If relevant_count is 0 or < 10, state clearly that sample size is zero or very low.\n"
            f"METRICS_JSON: {json.dumps(prompt_metrics, ensure_ascii=False)}"
        )

        new_errors: list[str] = []
        new_models: list[str] = []
        try:
            structured_llm = llm.with_structured_output(NarrativeDraft)
            narrative: NarrativeDraft = structured_llm.invoke(prompt)
            used_model = (
                getattr(llm, "last_model_used", None)
                or getattr(llm, "model_name", None)
                or "unknown"
            )
            new_models.append(str(used_model))
        except Exception as exc:
            new_errors.append(f"brief LLM failure: {type(exc).__name__}: {exc}")
            new_models.append("template")
            narrative = build_template_narrative(analysis, request)

        insights, rejected_keys = validate_insights(narrative.insights, metric_registry)
        all_models = dedupe_preserve_order(
            [*(state.get("models_used") or []), *new_models]
        )
        all_assumptions = dedupe_preserve_order(state.get("assumptions") or [])
        all_errors = dedupe_preserve_order([*(state.get("errors") or []), *new_errors])

        run_notes = RunNotes(
            qa_history=list(state.get("qa_history") or []),
            postings_collected=int(analysis.get("postings_collected") or 0),
            postings_deduped=int(analysis.get("postings_deduped") or 0),
            postings_analysed=int(analysis.get("relevant_count") or 0),
            full_descriptions_analysed=int(analysis.get("full_descriptions_analysed") or 0),
            snippet_only_excluded=int(analysis.get("snippet_only_excluded") or 0),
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
            narrative=narrative,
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
            "brief": narrative.executive_summary,
            "models_used": new_models,
            "errors": new_errors,
            "audit_log": [
                f"brief: generated MarketBrief ({len(insights)} insights, "
                f"rejected={len(rejected_keys)}) -> {output_paths['json']}"
            ],
        }

    return brief_node
