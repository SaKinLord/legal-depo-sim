"""Node functions for the deposition LangGraph.

Each node takes DepositionState and returns a partial state update dict.
Nodes that are not yet wired remain as stubs with placeholder returns.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import structlog

from src.graph.state import DepositionState
from src.llm.config import get_witness_llm

logger = structlog.get_logger()

# Load witness system prompt once at module level
_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "llm" / "prompts"
_WITNESS_SYSTEM_PROMPT = (_PROMPTS_DIR / "witness_base.txt").read_text(encoding="utf-8")


async def setup_session(state: DepositionState) -> dict:
    """Initialize session with case files and persona configuration.

    Loads the witness persona, sets max turns, and marks session active.
    Phase 2+ will load case docs via MCP here.
    """
    logger.info("setup_session", session_id=state.get("session_id"))
    return {
        "session_status": "active",
        "turn_count": 0,
        "is_objection_pending": False,
        "objection_ruling": None,
        "retrieved_docs": [],
        "mentor_feedback": None,
        "scores": None,
    }


async def start_deposition(state: DepositionState) -> dict:
    """Open the deposition with the witness's introductory statement.

    In the full system this text is sent to TTS for spoken output.
    """
    logger.info("start_deposition", session_id=state.get("session_id"))
    return {
        "current_speaker": "witness",
        "transcript": [
            {
                "speaker": "witness",
                "text": "I'm ready. Please state your name for the record.",
                "timestamp": _now(),
            }
        ],
    }


async def process_user_speech(state: DepositionState) -> dict:
    """Receive and process user speech from STT.

    Stub: no-op. In Phase 3+ this node receives transcribed audio
    from the voice pipeline and appends it to the transcript.
    """
    logger.info("process_user_speech", turn=state.get("turn_count"))
    return {}


async def check_objection(state: DepositionState) -> dict:
    """Evaluate the user's question for Federal Rules of Evidence violations.

    Stub: always returns no objection. In Phase 4+ the DeBERTa classifier
    runs here, with LLM fallback for uncertain cases.
    """
    logger.info("check_objection", turn=state.get("turn_count"))
    return {
        "is_objection_pending": False,
        "objection_ruling": None,
    }


async def witness_respond(state: DepositionState) -> dict:
    """Generate the witness's in-character response via LLM.

    Builds a message pair (system prompt + last user question) and
    calls the Qwen 3.5-0.8B witness preset. Phase 2+ will inject
    retrieved document context before the LLM call.
    """
    transcript = state.get("transcript", [])
    user_question = _last_user_text(transcript)

    logger.info(
        "witness_respond",
        turn=state.get("turn_count"),
        question=user_question,
    )

    try:
        llm = get_witness_llm()
        response = await llm.ainvoke([
            {"role": "system", "content": _WITNESS_SYSTEM_PROMPT},
            {"role": "user", "content": user_question},
        ])
        witness_text = response.content
    except Exception:
        logger.exception("witness_respond_llm_error")
        return {"session_status": "error"}

    return {
        "current_speaker": "witness",
        "transcript": [
            {
                "speaker": "witness",
                "text": witness_text,
                "timestamp": _now(),
            }
        ],
        "retrieved_docs": [],
    }


async def update_transcript(state: DepositionState) -> dict:
    """Increment turn counter after a complete exchange.

    This node runs after every witness response or sustained objection,
    advancing the examination loop toward max_turns.
    """
    new_count = state.get("turn_count", 0) + 1
    logger.info("update_transcript", turn_count=new_count)
    return {"turn_count": new_count}


async def run_mentor(state: DepositionState) -> dict:
    """Generate post-session feedback and scores.

    Stub: returns zeroed scores. In Phase 4+ the Mentor agent uses
    get_llm() with structured JSON output and scoring rubric templates.
    """
    logger.info(
        "run_mentor",
        session_id=state.get("session_id"),
        total_turns=state.get("turn_count"),
    )
    return {
        "mentor_feedback": {
            "summary": "[Mentor feedback placeholder]",
            "improvements": [],
            "strengths": [],
        },
        "scores": {
            "question_clarity": 0.0,
            "evidence_extraction": 0.0,
            "objection_handling": 0.0,
            "witness_control": 0.0,
            "overall": 0.0,
        },
    }


async def save_session(state: DepositionState) -> dict:
    """Persist transcript, scores, and session metadata.

    Stub: logs completion only. In Phase 2+ this writes to the
    transcript-store MCP server and PostgreSQL.
    """
    logger.info(
        "save_session",
        session_id=state.get("session_id"),
        turns=state.get("turn_count"),
        status="complete",
    )
    return {"session_status": "complete"}


def _now() -> str:
    """Return current UTC timestamp as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _last_user_text(transcript: list[dict]) -> str:
    """Extract the text of the most recent user utterance from the transcript."""
    for entry in reversed(transcript):
        if entry.get("speaker") == "user":
            return entry.get("text", "")
    return ""
