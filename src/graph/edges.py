"""Conditional edge functions for the deposition LangGraph.

Each function inspects DepositionState and returns a string key
that maps to the next node via add_conditional_edges.
"""

from __future__ import annotations

from src.graph.state import DepositionState


def has_objection(state: DepositionState) -> str:
    """Route based on opposing counsel's objection status.

    Returns:
        "sustained": Objection upheld — skip witness answer, re-ask.
        "overruled": Objection denied — witness proceeds to answer.
        "none": No objection raised.
    """
    if not state.get("is_objection_pending", False):
        return "none"
    if state.get("objection_ruling") == "sustained":
        return "sustained"
    return "overruled"


def session_complete(state: DepositionState) -> str:
    """Determine whether the examination loop should continue.

    Returns:
        "complete": Session is done — proceed to mentor feedback.
        "continue": More turns remaining — loop back to user input.
    """
    if state.get("session_status") in ("complete", "error"):
        return "complete"
    if state.get("turn_count", 0) >= state.get("max_turns", 10):
        return "complete"
    return "continue"
