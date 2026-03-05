"""Session lifecycle manager for the deposition simulator.

Wraps the compiled LangGraph with interrupt-based turn control.
Only one active session at a time (single GPU, single user constraint).
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import structlog
from langgraph.checkpoint.memory import MemorySaver

from src.graph.deposition_graph import build_deposition_graph

logger = structlog.get_logger()


class SessionConflictError(Exception):
    """Raised when attempting to start a second concurrent session."""


class SessionNotFoundError(Exception):
    """Raised when referencing a non-existent or inactive session."""


class SessionManager:
    """Manages a single concurrent deposition session.

    Uses LangGraph with interrupt_before=["user_input"] to pause
    the graph between turns, allowing the API to inject user text
    before resuming.
    """

    def __init__(self) -> None:
        self._checkpointer = MemorySaver()
        self._graph = build_deposition_graph(
            checkpointer=self._checkpointer,
            interrupt_before=["user_input"],
        )
        self._session_id: str | None = None
        self._config: dict | None = None

    @property
    def active_session_id(self) -> str | None:
        """Return the active session ID, or None if no session is running."""
        return self._session_id

    async def start_session(
        self,
        *,
        case_id: str = "default",
        difficulty: str = "junior",
        max_turns: int = 10,
        persona_id: str = "hostile_cfo",
    ) -> dict:
        """Start a new deposition session.

        Runs the graph through setup and start nodes, then pauses
        before user_input awaiting the first question.

        Args:
            case_id: Case file identifier for document retrieval.
            difficulty: Scenario difficulty level.
            max_turns: Maximum examination turns before auto-complete.
            persona_id: Witness persona identifier.

        Returns:
            Dict with session_id and opening witness greeting.

        Raises:
            SessionConflictError: If a session is already active.
        """
        if self._session_id is not None:
            raise SessionConflictError(
                f"Session {self._session_id} is already active. "
                "End it before starting a new one."
            )

        session_id = str(uuid4())
        config = {"configurable": {"thread_id": session_id}}

        initial_state = {
            "session_id": session_id,
            "case_id": case_id,
            "difficulty": difficulty,
            "max_turns": max_turns,
            "persona_id": persona_id,
            "transcript": [],
            "cited_exhibits": [],
        }

        logger.info(
            "session_start",
            session_id=session_id,
            case_id=case_id,
            difficulty=difficulty,
            max_turns=max_turns,
        )

        # Run setup → start → pause before user_input
        await self._graph.ainvoke(initial_state, config)

        snapshot = await self._graph.aget_state(config)
        state = snapshot.values

        self._session_id = session_id
        self._config = config

        # Extract the witness greeting from the opening transcript
        greeting = ""
        for entry in state.get("transcript", []):
            if entry.get("speaker") == "witness":
                greeting = entry.get("text", "")

        return {"session_id": session_id, "greeting": greeting}

    async def run_turn(self, session_id: str, user_text: str) -> dict:
        """Run one examination turn.

        Injects user text into the transcript, then resumes the graph
        through objection_check → witness → update. The graph pauses
        again before user_input, or runs to END if max_turns is reached.

        Args:
            session_id: Active session identifier.
            user_text: The user's question or statement.

        Returns:
            Dict with witness_response, objection (if any), turn_count,
            session_status, and scores/feedback if session completed.

        Raises:
            SessionNotFoundError: If session_id doesn't match active session.
        """
        self._validate_session(session_id)

        # Inject user utterance into transcript via state update.
        # Without as_node, the update acts as if user_input produced it,
        # so the graph resumes from objection_check (skipping the no-op
        # user_input node).
        await self._graph.aupdate_state(
            self._config,
            {
                "transcript": [
                    {
                        "speaker": "user",
                        "text": user_text,
                        "timestamp": _now(),
                    }
                ]
            },
        )

        logger.info(
            "session_turn",
            session_id=session_id,
            user_text=user_text[:100],
        )

        # Resume: objection_check → witness → update → pause or END
        await self._graph.ainvoke(None, self._config)

        snapshot = await self._graph.aget_state(self._config)
        state = snapshot.values
        completed = not snapshot.next
        errored = state.get("session_status") == "error"

        turn_result = _extract_turn_result(state.get("transcript", []))

        if completed or errored:
            logger.info(
                "session_finished",
                session_id=session_id,
                reason="completed" if completed else "error",
                turns=state.get("turn_count", 0),
            )
            self._session_id = None
            self._config = None

        return {
            **turn_result,
            "turn_count": state.get("turn_count", 0),
            "session_status": state.get("session_status", "active"),
            "scores": state.get("scores") if completed else None,
            "mentor_feedback": (
                state.get("mentor_feedback") if completed else None
            ),
        }

    async def get_status(self, session_id: str) -> dict:
        """Return current session metadata.

        Args:
            session_id: Active session identifier.

        Returns:
            Dict with session_id, status, turn_count, max_turns, difficulty.

        Raises:
            SessionNotFoundError: If session_id doesn't match active session.
        """
        self._validate_session(session_id)

        snapshot = await self._graph.aget_state(self._config)
        state = snapshot.values

        return {
            "session_id": session_id,
            "status": state.get("session_status", "unknown"),
            "turn_count": state.get("turn_count", 0),
            "max_turns": state.get("max_turns", 10),
            "difficulty": state.get("difficulty", "junior"),
        }

    async def end_session(self, session_id: str) -> dict:
        """End the session early, triggering mentor feedback.

        Jumps the graph past the examination loop directly to the
        mentor → save → END path.

        Args:
            session_id: Active session identifier.

        Returns:
            Dict with scores, mentor_feedback, and total_turns.

        Raises:
            SessionNotFoundError: If session_id doesn't match active session.
        """
        self._validate_session(session_id)

        logger.info("session_end_requested", session_id=session_id)

        # Jump to after "update" node with complete status.
        # The session_complete edge sees "complete" and routes
        # to mentor → save → END.
        await self._graph.aupdate_state(
            self._config,
            {"session_status": "complete"},
            as_node="update",
        )

        await self._graph.ainvoke(None, self._config)

        snapshot = await self._graph.aget_state(self._config)
        state = snapshot.values
        total_turns = state.get("turn_count", 0)

        self._session_id = None
        self._config = None

        logger.info(
            "session_ended",
            session_id=session_id,
            total_turns=total_turns,
        )

        return {
            "scores": state.get("scores"),
            "mentor_feedback": state.get("mentor_feedback"),
            "total_turns": total_turns,
        }

    def _validate_session(self, session_id: str) -> None:
        """Check that the given session_id matches the active session.

        Raises:
            SessionNotFoundError: If no session is active or IDs don't match.
        """
        if self._session_id is None:
            raise SessionNotFoundError("No active session.")
        if self._session_id != session_id:
            raise SessionNotFoundError(
                f"Session {session_id} not found. "
                f"Active session: {self._session_id}"
            )


def _now() -> str:
    """Return current UTC timestamp as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _extract_turn_result(transcript: list[dict]) -> dict:
    """Extract the latest witness response and any objection from transcript.

    Walks backward from the end of the transcript, stopping at the
    most recent user entry, collecting the witness response and any
    counsel objection in between.
    """
    witness_response = ""
    objection = None

    for entry in reversed(transcript):
        speaker = entry.get("speaker")
        if speaker == "witness" and not witness_response:
            witness_response = entry.get("text", "")
        elif speaker == "counsel" and objection is None:
            objection = {
                "text": entry.get("text", ""),
                **(entry.get("objection") or {}),
            }
        elif speaker == "user":
            break

    return {
        "witness_response": witness_response,
        "objection": objection,
    }
