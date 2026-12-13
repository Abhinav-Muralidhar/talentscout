"""Request assessment node with generic-title, state-scope, and no-repeat guards."""

import re
from typing import Any

from scout.config import SUPPORTED_COUNTRIES, ScoutConfig
from scout.schemas import AssessmentOutput, ClarificationTurn, HiringRequest
from scout.services.llm import ScoutLLM
from scout.state import GraphState

_UNUSABLE_VALUES: frozenset[str] = frozenset(
    {"", "unknown", "unspecified", "none", "n/a", "na", "anywhere", "any", "?"}
)
GENERIC_BASE_TITLES: frozenset[str] = frozenset(
    {
        "engineer",
        "engineers",
        "manager",
        "managers",
        "analyst",
        "analysts",
        "developer",
        "developers",
        "consultant",
        "consultants",
    }
)
_SENIORITY_PREFIXES: frozenset[str] = frozenset(
    {"junior", "jr", "senior", "sr", "lead", "principal", "staff", "associate"}
)
_GENERIC_TITLE_OPTIONS: dict[str, str] = {
    "engineer": "software, civil, mechanical, electrical, or data",
    "manager": "engineering, product, project, operations, or sales",
    "analyst": "data, business, financial, security, or operations",
    "developer": "backend, frontend, full-stack, mobile, or Python",
    "consultant": "management, IT, SAP, strategy, or HR",
}


def _generic_base_noun(role: str) -> str | None:
    tokens = [
        t
        for t in re.findall(r"[a-z0-9]+", role.lower())
        if t not in _SENIORITY_PREFIXES
    ]
    if len(tokens) == 1 and tokens[0] in GENERIC_BASE_TITLES:
        return tokens[0].rstrip("s")
    return None


def is_generic_title(role: str) -> bool:
    """Return True if role is a generic title without any specialism."""
    return _generic_base_noun(role) is not None


def _generic_title_question(role: str) -> str:
    base = _generic_base_noun(role) or role.strip().lower()
    options = _GENERIC_TITLE_OPTIONS.get(base, "specialism or domain")
    return f"What kind of {base} are you hiring for ({options})?"


def _clean_text(value: str | None) -> str | None:
    if not value:
        return None
    stripped = value.strip()
    if stripped.lower() in _UNUSABLE_VALUES or len(stripped) < 2:
        return None
    return stripped


def _clean_country(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.strip().lower()
    if normalized in SUPPORTED_COUNTRIES:
        return normalized
    return None


def _format_qa_history(qa_history: list[ClarificationTurn]) -> str:
    if not qa_history:
        return "None"
    lines = []
    for turn in qa_history:
        qs = "; ".join(turn.questions)
        lines.append(
            f"Round {turn.round} Questions: {qs}\nRound {turn.round} Answer: {turn.answer}"
        )
    return "\n".join(lines)


def _asked_topics(qa_history: list[ClarificationTurn]) -> tuple[set[str], set[str]]:
    """Infer already-asked clarification topics and exact questions from qa_history."""
    topics: set[str] = set()
    asked_texts: set[str] = set()
    for turn in qa_history:
        for question in turn.questions:
            norm = " ".join(question.lower().split())
            asked_texts.add(norm)
            if any(
                w in norm
                for w in ("what kind of", "specialism", "type of", "which role", "job role", "job title")
            ):
                topics.add("role")
            if any(w in norm for w in ("whole state", "statewide", "specific city")):
                topics.add("state_scope")
            if "country" in norm:
                topics.add("country")
            if any(w in norm for w in ("which city", "location", "where")):
                topics.add("location")
    return topics, asked_texts


def make_assess_node(llm: ScoutLLM, config: ScoutConfig):
    """Build the assess node that parses or clarifies a HiringRequest."""

    def assess_node(state: GraphState) -> dict[str, Any]:
        raw_request = state.get("raw_request") or ""
        qa_history = list(state.get("qa_history") or [])
        clarify_rounds = state.get("clarify_rounds") or 0
        asked_topics, asked_texts = _asked_topics(qa_history)

        prompt = (
            "Extract HiringRequest fields (role, country as ISO 2-letter code, "
            "location, location_scope as city/state/country, seniority, work_mode, currency) "
            "from the user's request and Q&A history.\n"
            "Rules:\n"
            "- Treat generic titles with no specialism (engineer, manager, analyst, developer, consultant) "
            "as ambiguous and ask for the specialism.\n"
            "- If location is a state/province (location_scope='state'), ask whether the user means "
            "statewide or a specific city.\n"
            "- If country is missing and cannot be inferred unambiguously from location, ask for country.\n"
            "- Infer country when unambiguous (e.g. Bangalore -> in, Texas -> us); do not ask if clear.\n"
            "- Never re-ask a topic already covered in qa_history.\n"
            f"raw_request: {raw_request}\n"
            f"qa_history:\n{_format_qa_history(qa_history)}"
        )

        try:
            structured_llm = llm.with_structured_output(AssessmentOutput)
            assessment: AssessmentOutput = structured_llm.invoke(prompt)
            used_model = (
                getattr(llm, "last_model_used", None)
                or getattr(llm, "model_name", None)
                or ""
            )
            model_updates = [str(used_model)] if used_model else []
        except Exception as exc:
            msg = "Unable to assess your hiring request due to an LLM failure. Please try again."
            return {
                "errors": [f"assess LLM failure: {type(exc).__name__}: {exc}"],
                "stop_reason": msg,
                "brief": msg,
                "audit_log": ["assess: LLM failure; ending run"],
            }

        role = _clean_text(assessment.role)
        location = _clean_text(assessment.location)
        country = _clean_country(assessment.country)
        location_scope = assessment.location_scope
        assumptions = list(assessment.assumptions)

        candidate_questions: list[str] = []
        if role is None and "role" not in asked_topics:
            candidate_questions.append("What target job role or title are you hiring for?")
        elif role is not None and is_generic_title(role) and "role" not in asked_topics:
            candidate_questions.append(_generic_title_question(role))

        if location is None and "location" not in asked_topics:
            candidate_questions.append("Which city, state, or country should we search in?")
        else:
            if location_scope == "state" and location is not None and "state_scope" not in asked_topics:
                candidate_questions.append(
                    f"Did you mean jobs statewide across {location}, or a specific city in {location}?"
                )
            if country is None and "country" not in asked_topics:
                candidate_questions.append(
                    f"Which 2-letter country should we search for '{location}' (e.g. in, us, gb)?"
                )

        if not candidate_questions and assessment.needs_clarification:
            for q in assessment.questions:
                cleaned_q = q.strip()
                norm_q = " ".join(cleaned_q.lower().split())
                if cleaned_q and norm_q not in asked_texts:
                    # Also ensure we don't re-ask an already asked topic
                    if "country" in norm_q and "country" in asked_topics:
                        continue
                    if any(w in norm_q for w in ("statewide", "whole state", "specific city")) and "state_scope" in asked_topics:
                        continue
                    if any(w in norm_q for w in ("what kind of", "role", "title", "specialism")) and "role" in asked_topics:
                        continue
                    if any(w in norm_q for w in ("location", "city", "where")) and "location" in asked_topics:
                        continue
                    candidate_questions.append(cleaned_q)

        questions = candidate_questions[:3]
        if questions and clarify_rounds < config.max_clarify_rounds:
            return {
                "questions": questions,
                "assumptions": assumptions,
                "models_used": model_updates,
                "audit_log": [
                    f"assess: clarification needed (round {clarify_rounds + 1}); "
                    f"asking {len(questions)} question(s)"
                ],
            }

        if role is None or location is None:
            msg = (
                "Stopping after clarification: target role or location "
                "is still missing or unusable."
            )
            return {
                "questions": [],
                "assumptions": assumptions,
                "models_used": model_updates,
                "stop_reason": msg,
                "brief": msg,
                "audit_log": [
                    "assess: role or location still unusable; ending run"
                ],
            }

        if is_generic_title(role) and "role" in asked_topics:
            assumptions.append(
                f"Proceeded with generic title {role!r} after clarification."
            )
        if location_scope == "state" and "state_scope" in asked_topics:
            assumptions.append(
                f"Proceeded with statewide search for {location!r} after clarification."
            )
        if country is None:
            country = "in"
            assumptions.append(
                "Assumed country='in' after clarification without an explicit country."
            )

        request = HiringRequest(
            role=role,
            country=country,
            location=location,
            location_scope=location_scope,
            seniority=assessment.seniority,
            work_mode=assessment.work_mode,
            currency=assessment.currency,
        )
        return {
            "request": request,
            "questions": [],
            "assumptions": assumptions,
            "models_used": model_updates,
            "audit_log": [
                f"assess: resolved role={request.role!r}, location={request.location!r}, "
                f"country={request.country}, scope={request.location_scope}"
            ],
        }

    return assess_node
