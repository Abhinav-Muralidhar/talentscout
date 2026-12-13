"""Human-in-the-loop clarification node using LangGraph interrupt()."""

from typing import Any

from langgraph.types import interrupt

from scout.schemas import ClarificationTurn
from scout.state import GraphState


def ask_user_node(state: GraphState) -> dict[str, Any]:
    """Pause via interrupt() to collect user answers; no LLM or side effects."""
    questions = list(state.get("questions") or [])
    next_round = (state.get("clarify_rounds") or 0) + 1
    raw_answer = interrupt(
        {
            "round": next_round,
            "questions": questions,
        }
    )
    answer = str(raw_answer).strip()
    qa_turn = ClarificationTurn(
        round=next_round,
        questions=questions,
        answer=answer,
    )
    return {
        "clarify_rounds": next_round,
        "answers": [answer],
        "qa_history": [qa_turn],
        "audit_log": [
            f"ask_user: collected round {next_round} answer ({len(answer)} chars)"
        ],
    }
