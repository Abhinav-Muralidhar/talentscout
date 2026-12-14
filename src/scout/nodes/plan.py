"""Search planning node creating the initial SearchPlan."""

import re
from typing import Any

from scout.config import ScoutConfig
from scout.schemas import SearchPlan
from scout.state import GraphState

_SENIORITY_SYNONYMS: dict[str, frozenset[str]] = {
    "senior": frozenset({"senior", "sr"}),
    "junior": frozenset({"junior", "jr"}),
    "intern": frozenset({"intern", "internship"}),
    "entry": frozenset({"entry", "graduate", "trainee"}),
    "mid": frozenset({"mid", "intermediate"}),
}


def build_initial_query(role: str, seniority: str | None) -> str:
    """Include explicit seniority in the initial search query without duplicating it."""
    cleaned_role = role.strip()
    if not seniority or not seniority.strip():
        return cleaned_role
    cleaned_seniority = seniority.strip()
    role_tokens = set(re.findall(r"[a-z0-9]+", cleaned_role.lower()))
    sen_lower = cleaned_seniority.lower()
    sen_markers = _SENIORITY_SYNONYMS.get(sen_lower, frozenset({sen_lower}))
    if role_tokens & sen_markers:
        return cleaned_role
    return f"{cleaned_seniority} {cleaned_role}"


def make_plan_node(config: ScoutConfig):
    """Create the initial search plan node with 30-day window and city-only distance."""

    def plan_node(state: GraphState) -> dict[str, Any]:
        request = state["request"]
        assert request is not None

        distance = (
            config.default_search_radius_km
            if request.location_scope == "city"
            else None
        )
        initial_query = build_initial_query(request.role, request.seniority)
        search_plan = SearchPlan(
            title_variants=[initial_query],
            country=request.country,
            location=request.location,
            distance=distance,
            max_days_old=config.initial_max_days_old,
            target_count=config.min_relevant_postings,
            stage="initial",
        )
        return {
            "search_plan": search_plan,
            "audit_log": [
                "plan: initial plan "
                f"role={request.role!r}, seniority={request.seniority!r}, "
                f"query={initial_query!r}, country={request.country}, "
                f"location={request.location!r}, distance={distance}, "
                f"max_days_old={search_plan.max_days_old}, target={search_plan.target_count}"
            ],
        }

    return plan_node
