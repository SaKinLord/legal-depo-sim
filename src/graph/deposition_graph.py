"""LangGraph state graph assembly for the deposition simulator.

Wires together all nodes and conditional edges into the full
examination loop: setup -> start -> [user_input -> retrieve_context
-> objection_check -> witness -> consistency_check -> update]
-> mentor -> save.
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from src.graph.edges import has_objection, session_complete
from src.graph.nodes import (
    check_objection,
    consistency_check,
    process_user_speech,
    retrieve_context,
    run_mentor,
    save_session,
    setup_session,
    start_deposition,
    update_transcript,
    witness_respond,
)
from src.graph.state import DepositionState


def build_deposition_graph(
    *,
    checkpointer=None,
    interrupt_before: list[str] | None = None,
):
    """Build and compile the deposition state graph.

    Args:
        checkpointer: LangGraph checkpointer for state persistence.
            Pass MemorySaver for interactive session support.
        interrupt_before: Node names where execution pauses.
            Pass ["user_input"] for turn-by-turn API control.

    Returns:
        Compiled LangGraph ready for invocation with an initial state.
    """
    g = StateGraph(DepositionState)

    # --- Nodes ---
    g.add_node("setup", setup_session)
    g.add_node("start", start_deposition)
    g.add_node("user_input", process_user_speech)
    g.add_node("retrieve_context", retrieve_context)
    g.add_node("objection_check", check_objection)
    g.add_node("witness", witness_respond)
    g.add_node("consistency_check", consistency_check)
    g.add_node("update", update_transcript)
    g.add_node("mentor", run_mentor)
    g.add_node("save", save_session)

    # --- Linear edges ---
    g.set_entry_point("setup")
    g.add_edge("setup", "start")
    g.add_edge("start", "user_input")

    # After user speaks, retrieve docs then check for objection
    g.add_edge("user_input", "retrieve_context")
    g.add_edge("retrieve_context", "objection_check")

    # --- Objection routing ---
    g.add_conditional_edges(
        "objection_check",
        has_objection,
        {
            "sustained": "update",   # log objection, skip witness, re-ask
            "overruled": "witness",  # objection denied, witness answers
            "none": "witness",       # no objection, witness answers
        },
    )

    g.add_edge("witness", "consistency_check")
    g.add_edge("consistency_check", "update")

    # --- Loop or end ---
    g.add_conditional_edges(
        "update",
        session_complete,
        {
            "continue": "user_input",
            "complete": "mentor",
        },
    )

    g.add_edge("mentor", "save")
    g.add_edge("save", END)

    return g.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_before,
    )
