"""Gemini LLM factory and deterministic FakeScoutLLM for offline/tests."""

from collections.abc import Callable, Sequence
import json
import os
import re
from typing import Any, Protocol

from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from scout.config import SUPPORTED_COUNTRIES, ScoutConfig
from scout.schemas import (
    AssessmentOutput,
    BroadenSuggestions,
    TitleRelevanceBatch,
    TitleRelevanceDecision,
)

_LOCATION_MAP: dict[str, tuple[str, str]] = {
    "bangalore": ("in", "city"),
    "bengaluru": ("in", "city"),
    "mumbai": ("in", "city"),
    "delhi": ("in", "city"),
    "new delhi": ("in", "city"),
    "hyderabad": ("in", "city"),
    "pune": ("in", "city"),
    "chennai": ("in", "city"),
    "kolkata": ("in", "city"),
    "karnataka": ("in", "state"),
    "maharashtra": ("in", "state"),
    "tamil nadu": ("in", "state"),
    "india": ("in", "country"),
    "london": ("gb", "city"),
    "manchester": ("gb", "city"),
    "uk": ("gb", "country"),
    "united kingdom": ("gb", "country"),
    "austin": ("us", "city"),
    "seattle": ("us", "city"),
    "san francisco": ("us", "city"),
    "new york": ("us", "city"),
    "texas": ("us", "state"),
    "california": ("us", "state"),
    "florida": ("us", "state"),
    "usa": ("us", "country"),
    "united states": ("us", "country"),
    "singapore": ("sg", "country"),
    "toronto": ("ca", "city"),
    "berlin": ("de", "city"),
    "sydney": ("au", "city"),
}

_GENERIC_TITLES: frozenset[str] = frozenset(
    {"engineer", "manager", "analyst", "developer", "consultant"}
)


class ScoutLLM(Protocol):
    """Minimal LangChain-compatible model interface used by Scout nodes."""

    def with_structured_output(self, schema: type[BaseModel]) -> Any: ...

    def bind_tools(self, tools: Sequence[Any]) -> Any: ...


def create_gemini_llm(
    config: ScoutConfig,
    api_key: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Create a configured ChatGoogleGenerativeAI instance without logging secrets."""
    resolved_key = (api_key or os.getenv("GOOGLE_API_KEY", "")).strip()
    if not resolved_key:
        raise ValueError("GOOGLE_API_KEY is required for live Gemini LLM calls.")
    return ChatGoogleGenerativeAI(
        model=config.llm_model,
        timeout=config.llm_timeout_seconds,
        max_retries=config.llm_max_retries,
        google_api_key=resolved_key,
    )


class _RunnableFunc:
    def __init__(self, fn: Callable[[Any], Any]) -> None:
        self._fn = fn

    def invoke(self, prompt_input: Any) -> Any:
        return self._fn(prompt_input)


def _prompt_to_text(prompt_input: Any) -> str:
    if isinstance(prompt_input, str):
        return prompt_input
    if isinstance(prompt_input, list):
        parts = []
        for msg in prompt_input:
            content = getattr(msg, "content", msg)
            parts.append(str(content))
        return "\n".join(parts)
    return str(prompt_input)


def _default_assess(prompt_text: str) -> AssessmentOutput:
    raw_match = re.search(r"raw_request:\s*(.+)", prompt_text, re.IGNORECASE)
    qa_matches = re.findall(r"Answer:\s*(.+)", prompt_text, re.IGNORECASE)
    raw_part = raw_match.group(1) if raw_match else prompt_text
    # Latest answers override earlier ambiguous tokens when extracting role/location
    ordered_texts = [*reversed(qa_matches), raw_part]
    combined = " ".join([raw_part, *qa_matches])
    combined_lower = combined.lower()

    role: str | None = None
    for text in ordered_texts:
        lower = text.lower()
        for candidate in (
            "backend software engineer",
            "data analyst",
            "data engineer",
            "data scientist",
            "software engineer",
            "product manager",
            "business analyst",
            "analytics engineer",
        ):
            if candidate in lower:
                role = candidate.title()
                break
        if role:
            break

    if role is None:
        for text in ordered_texts:
            for generic in _GENERIC_TITLES:
                if re.search(rf"\b{generic}\b", text, re.IGNORECASE):
                    role = generic.title()
                    break
            if role:
                break

    if role is None:
        role_match = re.search(
            r"(?:role|hiring|for|find)\s*[:=]?\s*([A-Za-z][A-Za-z /-]{2,40}?)(?:\s+in\s+|,|$)",
            combined,
            re.IGNORECASE,
        )
        if role_match:
            candidate_role = role_match.group(1).strip(" .,:;")
            if candidate_role.lower() not in {"jobs", "job", "roles", "someone", "help"}:
                role = candidate_role

    location: str | None = None
    country: str | None = None
    location_scope: str | None = None

    for text in ordered_texts:
        lower = text.lower()
        for place, (inferred_country, scope) in _LOCATION_MAP.items():
            if re.search(rf"\b{re.escape(place)}\b", lower):
                location = place.title() if place not in ("uk", "usa") else place.upper()
                country = inferred_country
                location_scope = scope
                break
        if location is not None:
            break

    if location is None:
        in_match = re.search(r"\bin\s+([A-Za-z][A-Za-z .]{1,35})", combined)
        if in_match:
            location = in_match.group(1).strip(" .,:;")
            location_scope = "city"

    if country is None:
        code_match = re.search(r"\bcountry\s*[:=]\s*([a-z]{2})\b", combined_lower)
        if code_match and code_match.group(1) in SUPPORTED_COUNTRIES:
            country = code_match.group(1)

    return AssessmentOutput(
        role=role,
        country=country,
        location=location,
        location_scope=location_scope,  # type: ignore[arg-type]
        needs_clarification=False,
        questions=[],
        assumptions=[],
    )


def _default_tool_calls(prompt_text: str) -> AIMessage:
    payload_match = re.search(r"SEARCH_PLAN_JSON:\s*(\{.*\})", prompt_text, re.DOTALL)
    query_match = re.search(r"SELECTED_QUERY:\s*(.+)", prompt_text)
    if not payload_match:
        return AIMessage(content="No search plan found.", tool_calls=[])

    plan = json.loads(payload_match.group(1))
    query = (
        query_match.group(1).strip()
        if query_match
        else (plan.get("title_variants") or [""])[0]
    )
    country = plan["country"]
    location = plan["location"]
    distance = plan.get("distance")
    max_days_old = plan.get("max_days_old")

    tool_calls = [
        {
            "id": f"call_{source}_0",
            "name": "search_jobs",
            "args": {
                "source": source,
                "query": query,
                "country": country,
                "location": location,
                "distance": distance,
                "max_days_old": max_days_old,
            },
        }
        for source in ("adzuna", "jsearch")
    ]
    return AIMessage(content="", tool_calls=tool_calls)


def _default_relevance(prompt_text: str) -> TitleRelevanceBatch:
    role_match = re.search(r"TARGET_ROLE:\s*(.+)", prompt_text)
    target_role = (role_match.group(1) if role_match else "").strip().lower()
    tokens = [t for t in re.findall(r"[a-z0-9]+", target_role) if len(t) > 2]

    items_match = re.search(r"TITLES_JSON:\s*(\[.*\])", prompt_text, re.DOTALL)
    items = json.loads(items_match.group(1)) if items_match else []

    decisions: list[TitleRelevanceDecision] = []
    for item in items:
        title_lower = str(item.get("title") or "").lower()
        is_rel = any(tok in title_lower for tok in tokens) if tokens else True
        decisions.append(
            TitleRelevanceDecision(
                source=str(item["source"]),
                id=str(item["id"]),
                relevant=is_rel,
                reason="keyword match" if is_rel else "title mismatch",
            )
        )
    return TitleRelevanceBatch(decisions=decisions)


def _default_broaden(prompt_text: str) -> BroadenSuggestions:
    role_match = re.search(r"TARGET_ROLE:\s*(.+)", prompt_text)
    role = (role_match.group(1) if role_match else "Analyst").strip()
    country_match = re.search(r"COUNTRY:\s*([a-z]{2})", prompt_text)
    country = country_match.group(1) if country_match else "in"
    country_label = {"in": "India", "gb": "United Kingdom", "us": "United States"}.get(
        country, country.upper()
    )
    return BroadenSuggestions(
        title_variants=[role, f"Business {role}", f"Senior {role}"],
        wider_location=country_label,
        wider_location_scope="country",
        assumption=f"Broadened search with title variants and country-level location '{country_label}'.",
    )


class FakeScoutLLM:
    """Deterministic test/offline LLM implementing structured output and tool binding."""

    def __init__(
        self,
        *,
        assess_fn: Callable[[str], AssessmentOutput] | None = None,
        tool_calls_fn: Callable[[str], AIMessage] | None = None,
        relevance_fn: Callable[[str], TitleRelevanceBatch] | None = None,
        broaden_fn: Callable[[str], BroadenSuggestions] | None = None,
    ) -> None:
        self._assess_fn = assess_fn or _default_assess
        self._tool_calls_fn = tool_calls_fn or _default_tool_calls
        self._relevance_fn = relevance_fn or _default_relevance
        self._broaden_fn = broaden_fn or _default_broaden

    def with_structured_output(self, schema: type[BaseModel]) -> _RunnableFunc:
        if schema is AssessmentOutput:
            return _RunnableFunc(lambda x: self._assess_fn(_prompt_to_text(x)))
        if schema is TitleRelevanceBatch:
            return _RunnableFunc(lambda x: self._relevance_fn(_prompt_to_text(x)))
        if schema is BroadenSuggestions:
            return _RunnableFunc(lambda x: self._broaden_fn(_prompt_to_text(x)))
        raise ValueError(f"Unsupported structured output schema: {schema.__name__}")

    def bind_tools(self, tools: Sequence[Any]) -> _RunnableFunc:
        return _RunnableFunc(lambda x: self._tool_calls_fn(_prompt_to_text(x)))
