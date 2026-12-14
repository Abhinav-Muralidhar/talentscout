"""Analysis node computing all deterministic Python market metrics."""

from collections.abc import Callable
from datetime import datetime
from typing import Any

from scout.config import ScoutConfig
from scout.domain.analytics import compute_market_analysis
from scout.domain.dedupe import dedupe_postings
from scout.domain.skills import is_full_description
from scout.state import GraphState


def make_analyse_node(
    config: ScoutConfig,
    clock: Callable[[], datetime] | None = None,
):
    """Build the pure-Python analysis node computing all numeric statistics."""

    def analyse_node(state: GraphState) -> dict[str, Any]:
        request = state.get("request")
        all_postings = list(state.get("postings") or [])
        deduped = dedupe_postings(all_postings)
        relevant = list(state.get("relevant_postings") or [])
        skill_batches = list(state.get("skill_batches") or [])
        failed_batches = list(state.get("failed_skill_batches") or [])

        eligible_full = sum(1 for p in relevant if is_full_description(p, config))
        snippet_excluded = len(relevant) - eligible_full
        truncated_total = sum(batch.truncated_count for batch in skill_batches)
        missing_skill_posting_ids: list[str] = []
        seen_missing_ids: set[str] = set()
        for batch in sorted(skill_batches, key=lambda b: b.batch_index):
            for missing_id in batch.missing_postings:
                if missing_id not in seen_missing_ids:
                    seen_missing_ids.add(missing_id)
                    missing_skill_posting_ids.append(missing_id)
        search_plan = state.get("search_plan")
        date_window_broadened = (
            search_plan is not None
            and search_plan.max_days_old > config.initial_max_days_old
        )
        using_saved_data = bool(state.get("using_saved_data"))

        excluded_role_phrases: list[str] = []
        if request and request.role:
            excluded_role_phrases.append(request.role)
        if search_plan and search_plan.title_variants:
            excluded_role_phrases.extend(search_plan.title_variants)

        analysis = compute_market_analysis(
            relevant_postings=relevant,
            skill_batches=skill_batches,
            total_matches=state.get("total_matches"),
            preferred_currency=request.currency if request else None,
            fallback_role=request.role if request else None,
            excluded_role_phrases=excluded_role_phrases,
            config=config,
            date_window_broadened=date_window_broadened,
            using_saved_data=using_saved_data,
            now=clock() if clock is not None else None,
        )

        new_assumptions: list[str] = []
        if using_saved_data:
            new_assumptions.append(
                "Skipped Hard-to-fill age rule because job data came from saved probe files."
            )
        if snippet_excluded > 0:
            new_assumptions.append(
                f"Excluded {snippet_excluded} snippet-only/short posting(s) from skill extraction; "
                f"used {analysis['full_descriptions_analysed']} full description(s) as denominator."
            )
        if truncated_total > 0:
            new_assumptions.append(
                f"Truncated {truncated_total} job description(s) to {config.max_description_chars_for_llm} "
                "chars for LLM skill extraction."
            )
        if len(relevant) == 0:
            new_assumptions.append(
                "Zero relevant postings found; no market numbers invented."
            )
        elif len(relevant) < config.outlook_min_evidenced_postings:
            new_assumptions.append(
                f"Only {len(relevant)} relevant posting(s) (< {config.outlook_min_evidenced_postings}); "
                "outlook defaulted to Competitive (low confidence, not evidenced)."
            )
        if failed_batches:
            new_assumptions.append(
                f"{len(failed_batches)} skill extraction batch(es) failed and were excluded from skill counts."
            )
        if missing_skill_posting_ids:
            new_assumptions.append(
                f"Excluded {len(missing_skill_posting_ids)} posting(s) missing from skill extraction after 1 retry "
                "from the skill denominator."
            )
        sal = analysis["salary"]
        req_cur = sal.get("requested_currency")
        actual_cur = sal.get("currency")
        if (
            sal.get("sample_size", 0) > 0
            and req_cur
            and actual_cur
            and req_cur != actual_cur
        ):
            new_assumptions.append(
                f"Requested currency {req_cur} differed from disclosed posting currency ({actual_cur}); "
                f"reported pay in local {actual_cur} with no currency conversion."
            )

        analysis_payload = {
            **analysis,
            "postings_collected": len(all_postings),
            "postings_deduped": len(deduped),
            "snippet_only_excluded": snippet_excluded,
            "missing_skill_postings": len(missing_skill_posting_ids),
            "missing_skill_posting_ids": missing_skill_posting_ids,
            "truncated_descriptions": truncated_total,
            "failed_skill_batches": len(failed_batches),
        }

        summary = (
            f"Analysed {len(relevant)} relevant postings "
            f"(full_descriptions={analysis['full_descriptions_analysed']}, "
            f"salary_n={analysis['salary']['sample_size']}, "
            f"outlook={analysis['outlook_label']})."
        )
        return {
            "analysis_metrics": analysis_payload,
            "analysis_summary": summary,
            "assumptions": new_assumptions,
            "audit_log": [
                f"analyse: relevant={len(relevant)}, full_desc={analysis['full_descriptions_analysed']}, "
                f"salary_n={analysis['salary']['sample_size']}, outlook={analysis['outlook_label']}"
            ],
        }

    return analyse_node
