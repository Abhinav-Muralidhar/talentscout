"""Search node binding @tool search_jobs, validating single-query args, and caps."""

from collections.abc import Callable
from dataclasses import dataclass
import json
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from scout.config import SUPPORTED_COUNTRIES, ScoutConfig
from scout.schemas import JobPosting, SearchPlan
from scout.services.adzuna import AdzunaCallCapError, AdzunaClient
from scout.services.jsearch import JSearchClient, JSearchCreditCapError
from scout.services.llm import ScoutLLM, read_llm_call_metadata
from scout.services.sources import JobSource
from scout.services.usage import UsageLimitError
from scout.state import GraphState

VALID_SOURCES: tuple[str, ...] = ("adzuna", "jsearch")


@dataclass
class RunSources:
    """Per-run source client container closed when a run completes."""

    adzuna: AdzunaClient | None = None
    jsearch: JSearchClient | None = None

    def close(self) -> None:
        if self.adzuna is not None:
            self.adzuna.close()
        if self.jsearch is not None:
            self.jsearch.close()

    def get(self, name: str) -> JobSource | None:
        if name == "adzuna":
            return self.adzuna
        if name == "jsearch":
            return self.jsearch
        return None


@tool
def search_jobs(
    source: str,
    query: str,
    country: str,
    location: str,
    distance: int | None = None,
    max_days_old: int | None = None,
) -> str:
    """Search a job board ('adzuna' or 'jsearch') with validated parameters."""
    return f"Planned search_jobs({source}, {query!r}, {country}, {location!r})"


@dataclass(frozen=True)
class _PlannedCall:
    source: str
    query: str
    country: str
    location: str
    distance: int | None
    max_days_old: int


def _select_query_for_attempt(plan: SearchPlan, attempt_index: int) -> str:
    if attempt_index == 1 and len(plan.title_variants) > 1:
        return plan.title_variants[1]
    return plan.title_variants[0]


def _jsearch_pages_for_attempt(attempt_index: int, config: ScoutConfig) -> int:
    if attempt_index < 2:
        return config.jsearch_max_pages_per_search
    return 1


def _fallback_calls(plan: SearchPlan, selected_query: str) -> list[_PlannedCall]:
    return [
        _PlannedCall(
            source=source,
            query=selected_query,
            country=plan.country,
            location=plan.location,
            distance=plan.distance,
            max_days_old=plan.max_days_old,
        )
        for source in VALID_SOURCES
    ]


def _validate_tool_call(
    tool_call: Any,
    plan: SearchPlan,
    selected_query: str,
    location_scope: str | None,
) -> _PlannedCall | None:
    if not isinstance(tool_call, dict) or tool_call.get("name") != "search_jobs":
        return None
    args = tool_call.get("args")
    if not isinstance(args, dict):
        return None

    source = str(args.get("source") or "").strip().lower()
    query = str(args.get("query") or "").strip()
    country = str(args.get("country") or "").strip().lower()
    location = str(args.get("location") or "").strip()
    distance = args.get("distance")
    max_days_old = args.get("max_days_old")

    if source not in VALID_SOURCES or query.lower() != selected_query.lower():
        return None
    if country not in SUPPORTED_COUNTRIES or country != plan.country:
        return None
    if not location:
        return None
    if (
        not isinstance(max_days_old, int)
        or isinstance(max_days_old, bool)
        or max_days_old < 1
    ):
        return None
    if distance is not None:
        if isinstance(distance, bool) or not isinstance(distance, int) or distance <= 0:
            return None
        if location_scope != "city":
            return None

    return _PlannedCall(
        source=source,
        query=selected_query,
        country=country,
        location=location,
        distance=distance if location_scope == "city" else None,
        max_days_old=max_days_old,
    )


def _plan_calls_from_llm(
    llm: ScoutLLM,
    plan: SearchPlan,
    selected_query: str,
    location_scope: str | None,
) -> tuple[list[_PlannedCall], list[str], list[str]]:
    notes: list[str] = []
    models_used: list[str] = []
    prompt = (
        "Call the search_jobs tool ONCE for 'adzuna' and ONCE for 'jsearch' "
        "using ONLY SELECTED_QUERY (never join variants or make extra calls).\n"
        f"SELECTED_QUERY: {selected_query}\n"
        f"SEARCH_PLAN_JSON: {json.dumps(plan.model_dump())}"
    )

    try:
        llm_with_tools = llm.bind_tools([search_jobs])
        response = llm_with_tools.invoke(prompt)
        used_model, fallback_note = read_llm_call_metadata(llm, "search")
        if used_model:
            models_used.append(used_model)
        if fallback_note:
            notes.append(fallback_note)
        raw_calls = getattr(response, "tool_calls", None) or []
    except Exception as exc:
        notes.append(
            f"search tool fallback: LLM tool call failed ({type(exc).__name__}); "
            "executed SearchPlan directly."
        )
        return _fallback_calls(plan, selected_query), notes, models_used

    if not raw_calls:
        notes.append(
            "search tool fallback: model returned no tool calls; executed SearchPlan directly."
        )
        return _fallback_calls(plan, selected_query), notes, models_used

    by_source: dict[str, _PlannedCall] = {}
    invalid_seen = False
    for raw_call in raw_calls:
        parsed = _validate_tool_call(raw_call, plan, selected_query, location_scope)
        if parsed is None or parsed.source in by_source:
            invalid_seen = True
        else:
            by_source[parsed.source] = parsed

    if not by_source:
        notes.append(
            "search tool fallback: model returned only invalid tool arguments; "
            "executed SearchPlan directly."
        )
        return _fallback_calls(plan, selected_query), notes, models_used

    if invalid_seen:
        notes.append(
            "search tool validation: dropped invalid or duplicate tool call arguments."
        )

    ordered_calls: list[_PlannedCall] = []
    added_missing = False
    for source in VALID_SOURCES:
        if source in by_source:
            ordered_calls.append(by_source[source])
        else:
            ordered_calls.append(
                _PlannedCall(
                    source=source,
                    query=selected_query,
                    country=plan.country,
                    location=plan.location,
                    distance=plan.distance,
                    max_days_old=plan.max_days_old,
                )
            )
            added_missing = True
    if added_missing:
        notes.append(
            "search: added missing planned source call to match SearchPlan."
        )

    return ordered_calls, notes, models_used


def _record_note_once(
    prefix: str,
    note: str,
    existing_assumptions: list[str],
    new_assumptions: list[str],
) -> None:
    if any(a.startswith(prefix) for a in existing_assumptions) or any(
        a.startswith(prefix) for a in new_assumptions
    ):
        return
    new_assumptions.append(f"{prefix}{note}")


def _record_cap_note_once(
    source: str,
    note: str,
    existing_assumptions: list[str],
    new_assumptions: list[str],
) -> None:
    _record_note_once(
        f"Skipped {source}: ",
        note,
        existing_assumptions,
        new_assumptions,
    )


def make_search_node(
    llm: ScoutLLM,
    get_run_sources: Callable[[str], RunSources],
    scout_config: ScoutConfig,
):
    """Build the search node executing one validated query per source."""

    def search_node(
        state: GraphState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        plan = state["search_plan"]
        request = state["request"]
        assert plan is not None and request is not None

        configurable = (config or {}).get("configurable") or {}
        thread_id = str(configurable.get("thread_id") or "default")
        attempt_index = state.get("search_attempts") or 0
        is_primary_search = attempt_index == 0
        sources = get_run_sources(thread_id)

        selected_query = _select_query_for_attempt(plan, attempt_index)
        planned_calls, planning_notes, search_models = _plan_calls_from_llm(
            llm,
            plan,
            selected_query,
            request.location_scope,
        )

        collected: list[JobPosting] = []
        new_errors: list[str] = []
        existing_assumptions = list(state.get("assumptions") or [])
        new_assumptions: list[str] = list(planning_notes)
        total_matches_update: dict[str, Any] = {}
        existing_total_matches = state.get("total_matches")
        sources_succeeded = 0

        work_mode = (request.work_mode or "").strip().lower()
        jsearch_work_from_home = True if work_mode == "remote" else None
        if work_mode == "remote":
            _record_note_once(
                "Remote filter scope: ",
                "work_from_home=True passed to JSearch; Adzuna has no remote filter, "
                "so Adzuna total_matches and salaries may include on-site roles.",
                existing_assumptions,
                new_assumptions,
            )
        elif work_mode in ("hybrid", "on-site"):
            _record_note_once(
                "Work mode limitation: ",
                f"no filtering applied for '{work_mode}' (neither Adzuna nor JSearch supports {work_mode} filtering).",
                existing_assumptions,
                new_assumptions,
            )

        for call in planned_calls:
            client = sources.get(call.source)
            if client is None:
                new_errors.append(f"{call.source}: source client not configured")
                continue

            if call.source == "adzuna":
                assert isinstance(client, AdzunaClient)
                if client.api_calls_used >= scout_config.adzuna_max_calls_per_run:
                    _record_cap_note_once(
                        "adzuna",
                        f"call cap reached ({scout_config.adzuna_max_calls_per_run}/{scout_config.adzuna_max_calls_per_run}).",
                        existing_assumptions,
                        new_assumptions,
                    )
                    continue
            else:
                assert isinstance(client, JSearchClient)
                remaining_credits = scout_config.jsearch_max_credits_per_run - client.credits_used
                if remaining_credits <= 0:
                    _record_cap_note_once(
                        "jsearch",
                        f"credit cap reached ({scout_config.jsearch_max_credits_per_run}/{scout_config.jsearch_max_credits_per_run}).",
                        existing_assumptions,
                        new_assumptions,
                    )
                    continue

            try:
                if call.source == "adzuna":
                    assert isinstance(client, AdzunaClient)
                    result = client.search(
                        country=call.country,
                        what=call.query,
                        where=call.location,
                        distance=call.distance,
                        max_days_old=call.max_days_old,
                        max_pages=1,
                    )
                    if (
                        is_primary_search
                        and existing_total_matches is None
                        and "total_matches" not in total_matches_update
                        and result.total_matches is not None
                    ):
                        total_matches_update["total_matches"] = result.total_matches
                else:
                    assert isinstance(client, JSearchClient)
                    page_budget = min(
                        _jsearch_pages_for_attempt(attempt_index, scout_config),
                        scout_config.jsearch_max_credits_per_run - client.credits_used,
                    )
                    result = client.search(
                        query=f"{call.query} in {call.location}",
                        country=call.country,
                        work_from_home=jsearch_work_from_home,
                        max_days_old=call.max_days_old,
                        max_pages=page_budget,
                    )

                collected.extend(result.postings)
                new_assumptions.extend(result.assumptions)
                new_assumptions.extend(result.warnings)
                sources_succeeded += 1
            except (AdzunaCallCapError, JSearchCreditCapError, UsageLimitError) as exc:
                _record_cap_note_once(
                    call.source,
                    str(exc),
                    existing_assumptions,
                    new_assumptions,
                )
            except Exception as exc:
                new_errors.append(
                    f"{call.source} ({call.query}): {type(exc).__name__}: {exc}"
                )

        both_sources_failed = (
            sources_succeeded == 0 and len(new_errors) >= len(VALID_SOURCES)
        )
        updates: dict[str, Any] = {
            "postings": collected,
            "search_attempts": attempt_index + 1,
            "last_search_both_failed": both_sources_failed,
            "errors": new_errors,
            "assumptions": new_assumptions,
            "models_used": search_models,
            "audit_log": [
                f"search: attempt {attempt_index + 1} ({plan.stage}, query={selected_query!r}) "
                f"collected {len(collected)} postings across {sources_succeeded} source(s), "
                f"{len(new_errors)} error(s)"
            ],
        }
        updates.update(total_matches_update)
        return updates

    return search_node
