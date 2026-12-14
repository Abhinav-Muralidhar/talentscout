"""Broaden node expanding search window/titles first, then location within country."""

import re
from typing import Any

from scout.config import ScoutConfig
from scout.nodes.filter import _SENIORITY_WORDS
from scout.schemas import BroadenSuggestions, SearchPlan
from scout.services.llm import ScoutLLM, read_llm_call_metadata
from scout.state import GraphState

_COUNTRY_DISPLAY_NAME: dict[str, str] = {
    "at": "Austria",
    "au": "Australia",
    "be": "Belgium",
    "br": "Brazil",
    "ca": "Canada",
    "ch": "Switzerland",
    "de": "Germany",
    "es": "Spain",
    "fr": "France",
    "gb": "United Kingdom",
    "in": "India",
    "it": "Italy",
    "mx": "Mexico",
    "nl": "Netherlands",
    "nz": "New Zealand",
    "pl": "Poland",
    "sg": "Singapore",
    "us": "United States",
    "za": "South Africa",
}


def _strip_seniority_tokens(phrase: str) -> str:
    tokens = [
        tok
        for tok in re.findall(r"[A-Za-z0-9+#.-]+", phrase.strip())
        if tok.lower().strip(".-") not in _SENIORITY_WORDS
    ]
    return " ".join(tokens).strip()


def _dedupe_variants(variants: list[str], primary_role: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for candidate in [primary_role, *variants]:
        cleaned = candidate.strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            ordered.append(cleaned)
    return ordered[:4]


def make_broaden_node(llm: ScoutLLM, config: ScoutConfig):
    """Build broaden node: attempt 1 = 90d + title variants; attempt 2 = wider location."""

    def broaden_node(state: GraphState) -> dict[str, Any]:
        request = state["request"]
        current_plan = state["search_plan"]
        assert request is not None and current_plan is not None

        next_attempt = (state.get("broaden_attempts") or 0) + 1
        new_errors: list[str] = []
        new_assumptions: list[str] = []

        prompt = (
            "Suggest broadening adjustments for a job search with too few results.\n"
            f"TARGET_ROLE: {request.role}\n"
            f"CURRENT_LOCATION: {current_plan.location}\n"
            f"COUNTRY: {request.country}\n"
            f"ATTEMPT: {next_attempt}"
        )

        suggestions: BroadenSuggestions | None = None
        new_models: list[str] = []
        try:
            structured_llm = llm.with_structured_output(BroadenSuggestions)
            suggestions = structured_llm.invoke(prompt)
            used_model, fallback_note = read_llm_call_metadata(
                llm, f"broaden attempt {next_attempt}"
            )
            if used_model:
                new_models.append(used_model)
            if fallback_note:
                new_assumptions.append(fallback_note)
        except Exception as exc:
            new_errors.append(f"broaden LLM failure: {type(exc).__name__}: {exc}")
            new_assumptions.append(
                f"Broaden step {next_attempt} LLM call failed; used deterministic fallback."
            )

        if next_attempt == 1:
            base_role = _strip_seniority_tokens(request.role) or request.role
            raw_variants = (
                suggestions.title_variants
                if suggestions and suggestions.title_variants
                else [base_role, f"Business {base_role}"]
            )
            cleaned_variants = [
                _strip_seniority_tokens(variant) or variant
                for variant in raw_variants
            ]
            title_variants = _dedupe_variants(cleaned_variants, base_role)
            updated_plan = SearchPlan(
                title_variants=title_variants,
                country=current_plan.country,
                location=current_plan.location,
                distance=current_plan.distance,
                max_days_old=config.broadened_max_days_old,
                target_count=current_plan.target_count,
                stage="broaden_days_titles",
            )
            initial_query = current_plan.title_variants[0]
            dropped_seniority = bool(request.seniority) or (
                _strip_seniority_tokens(initial_query).lower() != initial_query.lower()
            )
            if dropped_seniority:
                sen_label = request.seniority or "stated level"
                new_assumptions.append(
                    f"Broadened search (attempt 1): dropped seniority {sen_label!r} from query, "
                    f"set max_days_old={updated_plan.max_days_old} "
                    f"and title_variants={updated_plan.title_variants}."
                )
            else:
                new_assumptions.append(
                    f"Broadened search (attempt 1): max_days_old={updated_plan.max_days_old} "
                    f"and title_variants={updated_plan.title_variants}."
                )
            audit_entry = (
                f"broaden: attempt 1 set max_days_old={updated_plan.max_days_old}, "
                f"variants={updated_plan.title_variants}"
                + (f" (dropped seniority={request.seniority!r})" if dropped_seniority else "")
            )
        else:
            fallback_location = _COUNTRY_DISPLAY_NAME.get(
                request.country,
                request.country.upper(),
            )
            proposed = (
                suggestions.wider_location.strip()
                if suggestions and suggestions.wider_location
                else ""
            )
            wider_location = (
                proposed
                if proposed and proposed.lower() != current_plan.location.lower()
                else fallback_location
            )
            updated_plan = SearchPlan(
                title_variants=current_plan.title_variants,
                country=request.country,
                location=wider_location,
                distance=None,
                max_days_old=config.broadened_max_days_old,
                target_count=current_plan.target_count,
                stage="broaden_location",
            )
            new_assumptions.append(
                f"Broadened search (attempt 2): widened location to {wider_location!r} "
                f"(country={request.country}, distance=None)."
            )
            audit_entry = (
                f"broaden: attempt 2 widened location to {wider_location!r} "
                f"in {request.country} (distance=None)"
            )

        return {
            "search_plan": updated_plan,
            "broaden_attempts": next_attempt,
            "errors": new_errors,
            "assumptions": new_assumptions,
            "models_used": new_models,
            "audit_log": [audit_entry],
        }

    return broaden_node
