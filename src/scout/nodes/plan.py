"""Search planning node creating the initial SearchPlan."""

from typing import Any

from scout.config import ScoutConfig
from scout.schemas import SearchPlan
from scout.state import GraphState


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
        search_plan = SearchPlan(
            title_variants=[request.role],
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
                f"role={request.role!r}, country={request.country}, "
                f"location={request.location!r}, distance={distance}, "
                f"max_days_old={search_plan.max_days_old}, target={search_plan.target_count}"
            ],
        }

    return plan_node
