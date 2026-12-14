"""Gemini + Groq LLM factories, fallback wrapper, and FakeScoutLLM."""

from collections.abc import Callable, Sequence
import json
import os
import re
import threading
from typing import Any, Protocol

from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel

from scout.config import SUPPORTED_COUNTRIES, ScoutConfig
from scout.schemas import (
    AssessmentOutput,
    BroadenSuggestions,
    ExtractedPostingSkills,
    NarrativeDraft,
    NarrativeInsight,
    SkillBatchOutput,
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

_FAKE_SKILL_CANDIDATES: tuple[str, ...] = (
    "python",
    "sql",
    "excel",
    "power bi",
    "powerbi",
    "tableau",
    "r",
    "pandas",
    "spark",
    "aws",
    "azure",
    "microsoft azure",
    "gcp",
    "google cloud",
    "docker",
    "kubernetes",
    "k8s",
    "postgresql",
    "postgres",
    "snowflake",
    "bigquery",
    "google big query",
    "qlik sense",
    "qliksense",
    "sagemaker",
    "sage maker",
    "machine learning",
    "dbt",
    "looker",
)


class AllLLMsFailedError(RuntimeError):
    """Raised when both primary and fallback LLMs fail for an invocation."""


def is_token_limit_error(exc: Exception) -> bool:
    """Detect token-limit / payload-too-large errors from LLM providers."""
    status = getattr(exc, "status_code", None)
    if status == 413:
        return True
    msg = str(exc).lower()
    return any(
        marker in msg
        for marker in (
            "context_length_exceeded",
            "tokens per minute",
            "token limit",
            "maximum context length",
            "request too large",
            "rate_limit_exceeded",
            "too many tokens",
            "error code: 413",
        )
    )


class ScoutLLM(Protocol):
    """Minimal LangChain-compatible model interface used by Scout nodes."""

    def with_structured_output(self, schema: type[BaseModel]) -> Any: ...

    def bind_tools(self, tools: Sequence[Any]) -> Any: ...


class GroqScoutLLM:
    """ChatGroq wrapper enforcing json_schema structured output for gpt-oss-120b."""

    def __init__(self, chat_model: ChatGroq) -> None:
        self._chat = chat_model

    def with_structured_output(self, schema: type[BaseModel]) -> Any:
        return self._chat.with_structured_output(schema, method="json_schema")

    def bind_tools(self, tools: Sequence[Any]) -> Any:
        return self._chat.bind_tools(tools)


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


def create_groq_llm(
    config: ScoutConfig,
    api_key: str | None = None,
) -> GroqScoutLLM:
    """Create a configured GroqScoutLLM (openai/gpt-oss-120b) without logging secrets."""
    resolved_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
    if not resolved_key:
        raise ValueError("GROQ_API_KEY is required for live Groq LLM calls.")
    chat = ChatGroq(
        model_name=config.groq_model,
        request_timeout=config.llm_timeout_seconds,
        max_retries=config.llm_max_retries,
        groq_api_key=resolved_key,
    )
    return GroqScoutLLM(chat)


def create_live_llm(config: ScoutConfig) -> "FallbackScoutLLM":
    """Build Gemini primary + Groq fallback wrapper from environment keys."""
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    primary = create_gemini_llm(config, google_key) if google_key else None
    fallback = create_groq_llm(config, groq_key) if groq_key else None

    if primary is not None:
        return FallbackScoutLLM(
            primary=primary,
            primary_name=config.llm_model,
            fallback=fallback,
            fallback_name=config.groq_model,
        )
    if fallback is not None:
        return FallbackScoutLLM(
            primary=fallback,
            primary_name=config.groq_model,
            fallback=None,
            fallback_name=config.groq_model,
        )
    raise ValueError("GOOGLE_API_KEY or GROQ_API_KEY is required for live LLM calls.")


class _FallbackRunnable:
    def __init__(
        self,
        owner: "FallbackScoutLLM",
        build_runnable: Callable[[ScoutLLM], Any],
    ) -> None:
        self._owner = owner
        self._build = build_runnable

    def invoke(self, prompt_input: Any) -> Any:
        try:
            result = self._build(self._owner.primary).invoke(prompt_input)
            self._owner._record_call(self._owner.primary_name, fallback_reason=None)
            return result
        except Exception as primary_exc:
            if self._owner.fallback is None:
                raise AllLLMsFailedError(
                    f"{self._owner.primary_name} failed ({type(primary_exc).__name__}: {primary_exc}); "
                    "no fallback LLM configured."
                ) from None

            primary_error_type = type(primary_exc).__name__
            primary_kind = (
                "token-limit error"
                if is_token_limit_error(primary_exc)
                else primary_error_type
            )
            try:
                result = self._build(self._owner.fallback).invoke(prompt_input)
                self._owner._record_call(
                    self._owner.fallback_name,
                    fallback_reason=primary_error_type,
                )
                return result
            except Exception as fallback_exc:
                fallback_kind = (
                    "token-limit error"
                    if is_token_limit_error(fallback_exc)
                    else type(fallback_exc).__name__
                )
                raise AllLLMsFailedError(
                    f"Primary ({self._owner.primary_name}: {primary_kind}) and "
                    f"fallback ({self._owner.fallback_name}: {fallback_kind}) both failed."
                ) from None


class FallbackScoutLLM:
    """Thread-safe LLM wrapper trying primary then Groq fallback on any failure."""

    def __init__(
        self,
        *,
        primary: ScoutLLM,
        primary_name: str,
        fallback: ScoutLLM | None = None,
        fallback_name: str = "openai/gpt-oss-120b",
    ) -> None:
        self.primary = primary
        self.primary_name = primary_name
        self.fallback = fallback
        self.fallback_name = fallback_name
        self._lock = threading.Lock()
        self._local = threading.local()
        self._models_used: list[str] = []

    def _record_call(
        self,
        model_name: str,
        *,
        fallback_reason: str | None = None,
    ) -> None:
        with self._lock:
            if model_name not in self._models_used:
                self._models_used.append(model_name)
        self._local.last_model_used = model_name
        self._local.last_fallback_reason = fallback_reason

    @property
    def last_model_used(self) -> str | None:
        return getattr(self._local, "last_model_used", None)

    @property
    def last_fallback_reason(self) -> str | None:
        return getattr(self._local, "last_fallback_reason", None)

    def get_models_used(self) -> list[str]:
        with self._lock:
            return list(self._models_used)

    def reset_models_used(self) -> None:
        with self._lock:
            self._models_used.clear()
        self._local.last_model_used = None
        self._local.last_fallback_reason = None

    def with_structured_output(self, schema: type[BaseModel]) -> _FallbackRunnable:
        return _FallbackRunnable(self, lambda llm: llm.with_structured_output(schema))

    def bind_tools(self, tools: Sequence[Any]) -> _FallbackRunnable:
        return _FallbackRunnable(self, lambda llm: llm.bind_tools(tools))


def read_llm_call_metadata(llm: Any, step: str) -> tuple[str | None, str | None]:
    """Return (model_used, fallback_note) for the latest invoke on the current thread."""
    used_model = getattr(llm, "last_model_used", None) or getattr(
        llm, "model_name", None
    )
    fallback_reason = getattr(llm, "last_fallback_reason", None)
    model_str = str(used_model) if used_model else None
    if fallback_reason and model_str:
        return (
            model_str,
            f"LLM fallback at {step}: used {model_str} ({fallback_reason}).",
        )
    return model_str, None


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
            "java developer",
            "python developer",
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
            if candidate_role.lower() not in {
                "jobs",
                "job",
                "roles",
                "someone",
                "help",
                "remote",
                "hybrid",
                "on-site",
                "onsite",
            }:
                role = candidate_role

    seniority: str | None = None
    for pattern, label in (
        (r"\b(senior|sr\.?)\b", "Senior"),
        (r"\b(junior|jr\.?)\b", "Junior"),
        (r"\b(intern|internship)\b", "Intern"),
        (r"\b(entry(?:-level)?)\b", "Entry"),
        (r"\b(mid(?:-level)?|intermediate)\b", "Mid"),
        (r"\b(lead)\b", "Lead"),
        (r"\b(staff)\b", "Staff"),
        (r"\b(principal)\b", "Principal"),
    ):
        if re.search(pattern, combined_lower):
            seniority = label
            break

    work_mode: str | None = None
    if re.search(r"\b(remote|wfh|work from home)\b", combined_lower):
        work_mode = "remote"
    elif re.search(r"\bhybrid\b", combined_lower):
        work_mode = "hybrid"
    elif re.search(r"\b(on-site|onsite|on site)\b", combined_lower):
        work_mode = "on-site"

    currency: str | None = None
    cur_match = re.search(
        r"\b(USD|INR|GBP|EUR|CAD|AUD|SGD|CHF|BRL|MXN|NZD|PLN|ZAR)\b",
        combined,
        re.IGNORECASE,
    )
    if cur_match:
        currency = cur_match.group(1).upper()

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
            candidate_loc = in_match.group(1).strip(" .,:;")
            if candidate_loc.lower() not in {
                "remote",
                "hybrid",
                "on-site",
                "onsite",
                "usd",
                "inr",
                "gbp",
                "eur",
            }:
                location = candidate_loc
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
        seniority=seniority,
        work_mode=work_mode,
        currency=currency,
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
    from scout.nodes.filter import is_seniority_compatible, matches_role_or_variant

    role_match = re.search(r"TARGET_ROLE:\s*(.+)", prompt_text)
    target_role = (role_match.group(1) if role_match else "").strip()
    sen_match = re.search(r"SENIORITY:\s*(.+)", prompt_text)
    sen_raw = (sen_match.group(1) if sen_match else "").strip()
    requested_seniority = None if not sen_raw or sen_raw.lower() == "any" else sen_raw

    items_match = re.search(r"TITLES_JSON:\s*(\[.*\])", prompt_text, re.DOTALL)
    items = json.loads(items_match.group(1)) if items_match else []

    decisions: list[TitleRelevanceDecision] = []
    for idx, item in enumerate(items, start=1):
        title = str(item.get("title") or "")
        if target_role:
            is_rel = matches_role_or_variant(
                title, [target_role], seniority=requested_seniority
            )
        else:
            is_rel = is_seniority_compatible(title, requested_seniority)
        reason = "same role family" if is_rel else "outside role family or seniority"
        decisions.append(
            TitleRelevanceDecision(
                key=str(item.get("key") or f"p{idx}"),
                relevant=is_rel,
                reason=reason,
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


def _default_skills_batch(prompt_text: str) -> SkillBatchOutput:
    match = re.search(r"POSTINGS_JSON:\s*(\[.*\])", prompt_text, re.DOTALL)
    postings = json.loads(match.group(1)) if match else []
    results: list[ExtractedPostingSkills] = []
    for idx, item in enumerate(postings, start=1):
        text = f"{item.get('title', '')} {item.get('description', '')}".lower()
        found = [
            skill
            for skill in _FAKE_SKILL_CANDIDATES
            if re.search(rf"(?<![a-z0-9]){re.escape(skill)}(?![a-z0-9])", text)
        ]
        batch_key = str(item.get("key") or f"p{idx}")
        results.append(
            ExtractedPostingSkills(
                key=batch_key,
                skills=found,
            )
        )
    return SkillBatchOutput(items=results)


def _default_narrative(prompt_text: str) -> NarrativeDraft:
    metrics_match = re.search(r"METRICS_JSON:\s*(\{.*\})", prompt_text, re.DOTALL)
    metrics = json.loads(metrics_match.group(1)) if metrics_match else {}
    registry = metrics.get("metric_registry") or {}

    relevant_count = metrics.get("relevant_count", 0)
    outlook_label = metrics.get("outlook_label", "Competitive")
    outlook_reason = str(
        metrics.get("outlook_reason")
        or f"Rated {outlook_label} from computed metrics."
    )

    insights: list[NarrativeInsight] = []
    if "demand.relevant_count" in registry:
        total = metrics.get("total_matches")
        total_part = f" out of {total} primary Adzuna matches" if total is not None else ""
        insights.append(
            NarrativeInsight(
                text=f"Analysed {relevant_count} relevant posting(s){total_part}.",
                metric_key="demand.relevant_count",
            )
        )
    if "salary.median" in registry:
        sal = metrics.get("salary") or {}
        if int(sal.get("sample_size") or 0) < 5:
            insights.append(
                NarrativeInsight(
                    text=(
                        f"Verified annual pay data is too thin to headline a median "
                        f"({sal.get('sample_size')}/{relevant_count} postings, "
                        f"{sal.get('disclosure_share_pct')}% disclosure)."
                    ),
                    metric_key="salary.median",
                )
            )
        else:
            insights.append(
                NarrativeInsight(
                    text=(
                        f"Verified annual median pay is {sal.get('currency')} {sal.get('median'):,.0f} "
                        f"(P25-P75: {sal.get('currency')} {sal.get('p25'):,.0f}-{sal.get('p75'):,.0f})."
                    ),
                    metric_key="salary.median",
                )
            )
    if "skills.top_1" in registry:
        top_skills = metrics.get("top_skills") or []
        if top_skills:
            s0 = top_skills[0]
            full_n = registry["skills.top_1"]["n"]
            tied = [s for s in top_skills if s["posting_count"] == s0["posting_count"]]
            if len(tied) >= 2:
                names = ", ".join(s["skill"] for s in tied)
                skill_text = (
                    f"{names} each appear in {s0['share_pct']}% "
                    f"({s0['posting_count']}/{full_n}) of full descriptions."
                )
            else:
                skill_text = (
                    f"Top skill across full descriptions is {s0['skill']} "
                    f"({s0['posting_count']}/{full_n}, {s0['share_pct']}%)."
                )
            insights.append(
                NarrativeInsight(
                    text=skill_text,
                    metric_key="skills.top_1",
                )
            )
    if "employers.top_1" in registry:
        top_emps = metrics.get("top_employers") or []
        if top_emps:
            e0 = top_emps[0]
            insights.append(
                NarrativeInsight(
                    text=f"Top hiring employer is {e0['employer']} with {e0['posting_count']} posting(s).",
                    metric_key="employers.top_1",
                )
            )
    if "recency.older_than_stale_days" in registry:
        rec = metrics.get("recency") or {}
        pct = round((rec.get("older_than_stale_share") or 0.0) * 100.0, 1)
        insights.append(
            NarrativeInsight(
                text=(
                    f"{rec.get('older_than_stale_days')}/{rec.get('dated_count')} dated posting(s) "
                    f"({pct}%) are older than {rec.get('stale_days')} days."
                ),
                metric_key="recency.older_than_stale_days",
            )
        )

    return NarrativeDraft(
        outlook_reason=outlook_reason,
        executive_summary=f"Market outlook is {outlook_label} across {relevant_count} relevant posting(s).",
        insights=insights[:5],
    )


class FakeScoutLLM:
    """Deterministic test/offline LLM implementing structured output and tool binding."""

    def __init__(
        self,
        *,
        model_name: str = "fake-llm",
        assess_fn: Callable[[str], AssessmentOutput] | None = None,
        tool_calls_fn: Callable[[str], AIMessage] | None = None,
        relevance_fn: Callable[[str], TitleRelevanceBatch] | None = None,
        broaden_fn: Callable[[str], BroadenSuggestions] | None = None,
        skills_fn: Callable[[str], SkillBatchOutput] | None = None,
        narrative_fn: Callable[[str], NarrativeDraft] | None = None,
    ) -> None:
        self.model_name = model_name
        self._assess_fn = assess_fn or _default_assess
        self._tool_calls_fn = tool_calls_fn or _default_tool_calls
        self._relevance_fn = relevance_fn or _default_relevance
        self._broaden_fn = broaden_fn or _default_broaden
        self._skills_fn = skills_fn or _default_skills_batch
        self._narrative_fn = narrative_fn or _default_narrative

    def with_structured_output(self, schema: type[BaseModel]) -> _RunnableFunc:
        if schema is AssessmentOutput:
            return _RunnableFunc(lambda x: self._assess_fn(_prompt_to_text(x)))
        if schema is TitleRelevanceBatch:
            return _RunnableFunc(lambda x: self._relevance_fn(_prompt_to_text(x)))
        if schema is BroadenSuggestions:
            return _RunnableFunc(lambda x: self._broaden_fn(_prompt_to_text(x)))
        if schema is SkillBatchOutput:
            return _RunnableFunc(lambda x: self._skills_fn(_prompt_to_text(x)))
        if schema is NarrativeDraft:
            return _RunnableFunc(lambda x: self._narrative_fn(_prompt_to_text(x)))
        raise ValueError(f"Unsupported structured output schema: {schema.__name__}")

    def bind_tools(self, tools: Sequence[Any]) -> _RunnableFunc:
        return _RunnableFunc(lambda x: self._tool_calls_fn(_prompt_to_text(x)))
