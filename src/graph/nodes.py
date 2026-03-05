"""Node functions for the deposition LangGraph.

Each node takes DepositionState and returns a partial state update dict.
Nodes that are not yet wired remain as stubs with placeholder returns.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import structlog

from src.graph.state import DepositionState, DocChunk
from src.llm.config import get_witness_llm
from src.rag.embedder import embed_query
from src.rag.vector_store import VectorStore

logger = structlog.get_logger()

# Load witness system prompt once at module level
_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "llm" / "prompts"
_WITNESS_SYSTEM_PROMPT = (_PROMPTS_DIR / "witness_base.txt").read_text(encoding="utf-8")

# RAG configuration — reads the same env var as document-repo MCP server
_COLLECTION_NAME = os.environ.get("DOCUMENT_COLLECTION", "DepositionDocuments")
_MAX_RAG_TOKENS = 500

# Lazy singleton for vector store access
_vector_store: VectorStore | None = None


async def _get_vector_store() -> VectorStore:
    """Return the shared VectorStore, connecting on first use.

    If connect() fails, the exception propagates to the caller
    (retrieve_context catches it and returns empty chunks).
    """
    global _vector_store
    if _vector_store is None:
        store = VectorStore()
        await store.connect()
        _vector_store = store
    return _vector_store


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------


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
        "rag_chunks": [],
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


async def retrieve_context(state: DepositionState) -> dict:
    """Retrieve relevant document chunks for the current user question.

    Calls VectorStore + embedder directly rather than through the MCP
    client to avoid serialisation overhead for in-process retrieval.
    The graph calls this deterministically every turn — the 0.8B LLM
    never decides when to search.

    On failure (Weaviate down, empty results, etc.) returns empty
    rag_chunks so the graph continues with graceful degradation.
    """
    transcript = state.get("transcript", [])
    user_question = _last_user_text(transcript)

    if not user_question:
        logger.warning("retrieve_context_no_question")
        return {"rag_chunks": []}

    try:
        store = await _get_vector_store()
        query_vec = embed_query(user_question)
        chunks = await store.search(
            _COLLECTION_NAME, query_vec, top_k=2,
        )
    except Exception:
        logger.warning("retrieve_context_failed", exc_info=True)
        return {"rag_chunks": []}

    logger.info(
        "retrieve_context",
        question=user_question[:80],
        chunks=len(chunks),
    )
    return {"rag_chunks": chunks}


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

    Builds a message pair (system prompt + optional RAG context + last
    user question) and calls the Qwen 3.5-0.8B witness preset.
    RAG context is capped at 500 tokens to respect the prompt budget.
    """
    transcript = state.get("transcript", [])
    user_question = _last_user_text(transcript)
    rag_chunks = state.get("rag_chunks", [])

    logger.info(
        "witness_respond",
        turn=state.get("turn_count"),
        question=user_question,
        rag_chunks=len(rag_chunks),
    )

    # Build system prompt with optional RAG context
    system_content = _WITNESS_SYSTEM_PROMPT
    rag_context = _format_rag_context(rag_chunks)
    if rag_context:
        system_content = f"{_WITNESS_SYSTEM_PROMPT}\n\n{rag_context}"

    try:
        llm = get_witness_llm()
        response = await llm.ainvoke([
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_question},
        ])
        witness_text = response.content
    except Exception:
        logger.exception("witness_respond_llm_error")
        return {"session_status": "error"}

    # Collect exhibit IDs cited via RAG
    cited = [
        c.get("exhibit_id", "")
        for c in rag_chunks
        if c.get("exhibit_id")
    ]

    return {
        "current_speaker": "witness",
        "transcript": [
            {
                "speaker": "witness",
                "text": witness_text,
                "timestamp": _now(),
                "docs_cited": cited,
            }
        ],
        "retrieved_docs": rag_chunks,
        "cited_exhibits": cited,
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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now() -> str:
    """Return current UTC timestamp as ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _last_user_text(transcript: list[dict]) -> str:
    """Extract the text of the most recent user utterance from the transcript."""
    for entry in reversed(transcript):
        if entry.get("speaker") == "user":
            return entry.get("text", "")
    return ""


def _format_rag_context(
    chunks: list[DocChunk],
    max_tokens: int = _MAX_RAG_TOKENS,
) -> str:
    """Format retrieved chunks as exhibit references for the witness prompt.

    Output format:
        Relevant documents:
        [Exhibit A - source.pdf]: chunk text here...
        [Exhibit B - other.pdf]: chunk text here...

    Total output is trimmed to max_tokens (default 500) to stay within
    the RAG context budget defined in CLAUDE.md.

    Args:
        chunks: DocChunk dicts from vector search.
        max_tokens: Hard token ceiling for the formatted context.

    Returns:
        Formatted string, or empty string if no chunks.
    """
    if not chunks:
        return ""

    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    header = "Relevant documents:"
    lines = [header]
    total_tokens = len(header.split())

    for i, chunk in enumerate(chunks):
        label = labels[i] if i < len(labels) else str(i)
        source = chunk.get("source_doc", "unknown")
        text = chunk.get("text", "")
        prefix = f"[Exhibit {label} - {source}]:"

        prefix_tokens = len(prefix.split())
        text_tokens = len(text.split())

        if total_tokens + prefix_tokens + text_tokens > max_tokens:
            # Trim this chunk's text to fit remaining budget
            remaining = max_tokens - total_tokens - prefix_tokens
            if remaining > 5:
                words = text.split()
                trimmed = " ".join(words[:remaining])
                lines.append(f"{prefix} {trimmed}...")
            break

        lines.append(f"{prefix} {text}")
        total_tokens += prefix_tokens + text_tokens

    return "\n".join(lines)
