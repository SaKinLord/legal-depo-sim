"""Node functions for the deposition LangGraph.

Each node takes DepositionState and returns a partial state update dict.
Nodes that are not yet wired remain as stubs with placeholder returns.
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone
from pathlib import Path

import structlog

from src.agents.counsel import CounselAction, OpposingCounsel
from src.agents.mentor import DepositionMentor
from src.agents.persona_engine import PersonaEngine
from src.classifier.consistency_checker import ConsistencyChecker
from src.classifier.objection_model import ObjectionClassifier
from src.graph.state import DepositionState, DocChunk
from src.guardrails.config import ENABLE_CONTENT_FILTER, ENABLE_PII_SCRUB
from src.guardrails.content_filter import ContentFilter
from src.guardrails.pii_scrubber import PIIScrubber
from src.llm.config import get_counsel_llm, get_mentor_llm, get_witness_llm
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

# Lazy singleton for persona engine
_persona_engine: PersonaEngine | None = None

# Lazy singleton for consistency checker
_consistency_checker: ConsistencyChecker | None = None

# Lazy singleton for objection classifier + opposing counsel
_classifier: ObjectionClassifier | None = None
_counsel: OpposingCounsel | None = None

# Lazy singleton for mentor agent
_mentor: DepositionMentor | None = None

# Lazy singletons for guardrails (instantiated once, reused)
_pii_scrubber: PIIScrubber | None = None
_content_filter: ContentFilter | None = None

# Per-singleton locks to prevent concurrent double-initialisation
_consistency_lock = asyncio.Lock()
_counsel_lock = asyncio.Lock()
_mentor_lock = asyncio.Lock()
_vector_store_lock = asyncio.Lock()


def _get_pii_scrubber() -> PIIScrubber:
    """Return the shared PIIScrubber, creating on first use."""
    global _pii_scrubber
    if _pii_scrubber is None:
        _pii_scrubber = PIIScrubber()
    return _pii_scrubber


def _get_content_filter() -> ContentFilter:
    """Return the shared ContentFilter, creating on first use."""
    global _content_filter
    if _content_filter is None:
        _content_filter = ContentFilter()
    return _content_filter


def _get_persona_engine() -> PersonaEngine:
    """Return the shared PersonaEngine, creating on first use."""
    global _persona_engine
    if _persona_engine is None:
        _persona_engine = PersonaEngine()
    return _persona_engine


async def _get_consistency_checker() -> ConsistencyChecker:
    """Return the shared ConsistencyChecker, creating on first use."""
    global _consistency_checker
    async with _consistency_lock:
        if _consistency_checker is None:
            _consistency_checker = ConsistencyChecker()
    return _consistency_checker


async def _get_counsel() -> OpposingCounsel:
    """Return the shared OpposingCounsel, loading the classifier on first use.

    The DeBERTa model is loaded once and reused across all graph turns.
    """
    global _classifier, _counsel
    async with _counsel_lock:
        if _counsel is None:
            _classifier = ObjectionClassifier()
            _counsel = OpposingCounsel(
                classifier=_classifier,
                llm=get_counsel_llm(),
            )
    return _counsel


async def _get_mentor() -> DepositionMentor:
    """Return the shared DepositionMentor, creating on first use."""
    global _mentor
    async with _mentor_lock:
        if _mentor is None:
            _mentor = DepositionMentor(llm=get_mentor_llm())
    return _mentor


async def _get_vector_store() -> VectorStore:
    """Return the shared VectorStore, connecting on first use.

    If connect() fails, the exception propagates to the caller
    (retrieve_context catches it and returns empty chunks).
    """
    global _vector_store
    async with _vector_store_lock:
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

    Loads the witness persona based on state["persona_id"] (defaults to
    hostile_cfo). Stores the resolved persona config in state for use
    by witness_respond.
    """
    persona_id = state.get("persona_id", "hostile_cfo")
    logger.info(
        "setup_session",
        session_id=state.get("session_id"),
        persona_id=persona_id,
    )

    engine = _get_persona_engine()
    try:
        persona = engine.load_persona(persona_id)
    except KeyError:
        logger.warning("unknown_persona_falling_back", persona_id=persona_id)
        persona = engine.load_persona("hostile_cfo")
        persona_id = "hostile_cfo"

    return {
        "session_status": "active",
        "turn_count": 0,
        "persona_id": persona_id,
        "witness_persona": {
            "name": persona.name,
            "title": persona.role,
            "company": "Meridian Technologies Inc.",
            "demeanor": ", ".join(persona.personality_traits),
            "system_prompt": persona.system_prompt_template,
        },
        "is_objection_pending": False,
        "objection_ruling": None,
        "retrieved_docs": [],
        "rag_chunks": [],
        "consistency_flags": [],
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

    Applies guardrails before text enters the graph:
    1. PII scrubbing — redacts personal info from user input.
    2. Content filter — blocks legal advice requests and harmful content.

    If guardrails block the input, returns an error-status update
    so downstream nodes can handle it gracefully.
    """
    logger.info("process_user_speech", turn=state.get("turn_count"))

    transcript = state.get("transcript", [])
    user_text = _last_user_text(transcript)

    if not user_text:
        return {}

    # PII scrubbing on input
    pii_modified = False
    if ENABLE_PII_SCRUB:
        scrubber = _get_pii_scrubber()
        scrub_result = scrubber.scrub(user_text)
        if scrub_result.was_modified:
            logger.info(
                "pii_scrubbed_input",
                pii_count=len(scrub_result.pii_found),
            )
            user_text = scrub_result.cleaned_text
            pii_modified = True

    # Content filter on input (runs on scrubbed text when PII was modified)
    if ENABLE_CONTENT_FILTER:
        cfilter = _get_content_filter()
        filter_result = cfilter.check_input(user_text)
        if not filter_result.is_safe:
            logger.warning(
                "content_filter_blocked",
                reason=filter_result.blocked_reason,
            )
            return {
                "session_status": "blocked",
                "transcript": [
                    {
                        "role": "witness",
                        "text": "I cannot respond to that question.",
                    }
                ],
            }

    # If PII was scrubbed, update the transcript with the cleaned text
    if pii_modified and transcript:
        last_entry = transcript[-1].copy()
        last_entry["text"] = user_text
        return {"transcript": [last_entry]}

    return {}


async def retrieve_context(state: DepositionState) -> dict:
    """Retrieve relevant document chunks for the current user question.

    Calls VectorStore + embedder directly rather than through the MCP
    client to avoid serialisation overhead for in-process retrieval.
    The graph calls this deterministically every turn — the 4B LLM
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
            _COLLECTION_NAME,
            query_vec,
            top_k=2,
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

    Uses the two-stage pipeline:
    1. DeBERTa classifier (CPU, <50ms) decides IF there's an objection.
    2. If yes, counsel LLM (temp=0.2, max_tokens=60) generates spoken text.
    3. Result is stored in state for the has_objection edge function.
    """
    transcript = state.get("transcript", [])
    user_question = _last_user_text(transcript)

    if not user_question:
        logger.warning("check_objection_no_question")
        return {
            "is_objection_pending": False,
            "objection_ruling": None,
            "objection_detail": None,
        }

    logger.info("check_objection", turn=state.get("turn_count"))

    try:
        counsel = await _get_counsel()
        action: CounselAction = await counsel.evaluate_question(user_question)
    except Exception:
        logger.exception("check_objection_error")
        return {
            "is_objection_pending": False,
            "objection_ruling": None,
            "objection_detail": None,
        }

    if not action.has_objection:
        return {
            "is_objection_pending": False,
            "objection_ruling": None,
            "objection_detail": None,
        }

    # Objection raised — add counsel entry to transcript
    return {
        "is_objection_pending": True,
        "objection_ruling": "sustained",
        "objection_detail": {
            "type": action.objection_type,
            "rule": action.rule_number,
            "confidence": action.confidence,
        },
        "current_speaker": "counsel",
        "transcript": [
            {
                "speaker": "counsel",
                "text": action.spoken_text,
                "timestamp": _now(),
                "objection": {
                    "type": action.objection_type,
                    "rule": action.rule_number,
                    "confidence": action.confidence,
                },
            }
        ],
    }


async def witness_respond(state: DepositionState) -> dict:
    """Generate the witness's in-character response via LLM.

    Uses PersonaEngine to build persona-aware system prompts when a
    persona is loaded, with fallback to witness_base.txt otherwise.
    RAG context is capped at 500 tokens to respect the prompt budget.
    """
    transcript = state.get("transcript", [])
    user_question = _last_user_text(transcript)
    rag_chunks = state.get("rag_chunks", [])
    persona_id = state.get("persona_id")

    logger.info(
        "witness_respond",
        turn=state.get("turn_count"),
        question=user_question,
        rag_chunks=len(rag_chunks),
        persona_id=persona_id,
    )

    rag_context = _format_rag_context(rag_chunks)

    # Build system prompt: persona-aware or fallback
    if persona_id:
        engine = _get_persona_engine()
        try:
            persona = engine.load_persona(persona_id)
            system_content = engine.build_witness_prompt(persona, rag_context)
        except KeyError:
            logger.warning("persona_not_found_fallback", persona_id=persona_id)
            system_content = _WITNESS_SYSTEM_PROMPT
            if rag_context:
                system_content = f"{system_content}\n\n{rag_context}"
    else:
        system_content = _WITNESS_SYSTEM_PROMPT
        if rag_context:
            system_content = f"{system_content}\n\n{rag_context}"

    try:
        llm = get_witness_llm()
        response = await llm.ainvoke(
            [
                {"role": "system", "content": system_content},
                {"role": "user", "content": user_question},
            ]
        )
        witness_text = response.content
    except Exception:
        logger.exception("witness_respond_llm_error")
        return {"session_status": "error"}

    # PII scrubbing on output
    if ENABLE_PII_SCRUB:
        scrubber = _get_pii_scrubber()
        scrub_result = scrubber.scrub(witness_text)
        if scrub_result.was_modified:
            logger.info("pii_scrubbed_output", pii_count=len(scrub_result.pii_found))
            witness_text = scrub_result.cleaned_text

    # Content filter on output
    if ENABLE_CONTENT_FILTER:
        cfilter = _get_content_filter()
        filter_result = cfilter.check_output(witness_text)
        if not filter_result.is_safe:
            logger.warning("content_filter_output_blocked")
            witness_text = "I don't recall the specifics of that."

    # Collect exhibit IDs cited via RAG
    cited = [c.get("exhibit_id", "") for c in rag_chunks if c.get("exhibit_id")]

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


async def consistency_check(state: DepositionState) -> dict:
    """Check the witness's latest response for contradictions.

    Compares the most recent witness statement against all prior witness
    statements using embedding-based cosine similarity on CPU. Flags
    potential contradictions for the mentor to reference later.

    Does NOT block the response — just flags it in state.
    """
    transcript = state.get("transcript", [])

    # Collect all witness statements
    witness_statements = [
        entry.get("text", "")
        for entry in transcript
        if entry.get("speaker") == "witness" and entry.get("text")
    ]

    if len(witness_statements) < 2:
        return {}

    new_statement = witness_statements[-1]
    previous = witness_statements[:-1]

    try:
        checker = await _get_consistency_checker()
        result = checker.check_consistency(new_statement, previous)
    except Exception:
        logger.exception("consistency_check_error")
        return {}

    if result.is_consistent:
        return {}

    # Flag the inconsistency for mentor feedback
    flag = {
        "new_statement": new_statement[:200],
        "contradicted_statement": (result.contradicted_statement or "")[:200],
        "score": round(result.contradiction_score, 4),
        "turn": state.get("turn_count", 0),
    }

    logger.warning(
        "consistency_flag",
        score=flag["score"],
        turn=flag["turn"],
    )

    return {"consistency_flags": [flag]}


async def update_transcript(state: DepositionState) -> dict:
    """Increment turn counter after a complete exchange.

    This node runs after every witness response or sustained objection,
    advancing the examination loop toward max_turns.
    """
    new_count = state.get("turn_count", 0) + 1
    logger.info("update_transcript", turn_count=new_count)
    return {"turn_count": new_count}


async def run_mentor(state: DepositionState) -> dict:
    """Generate post-session feedback and scores via the Mentor LLM.

    Calls DepositionMentor to analyse the transcript, consistency flags,
    and objection history. Produces structured JSON scores (1-10) for
    clarity, strategy, professionalism, evidence_use, and overall.

    After scoring, logs session metrics to MLflow if a tracker is available.
    """
    logger.info(
        "run_mentor",
        session_id=state.get("session_id"),
        total_turns=state.get("turn_count"),
    )

    mentor = await _get_mentor()

    try:
        feedback = await mentor.generate_feedback(state)
    except Exception:
        logger.exception("run_mentor_error")
        return {
            "mentor_feedback": {
                "summary": "[Mentor feedback unavailable]",
                "improvements": [],
                "strengths": [],
            },
            "scores": {
                "question_clarity": 5.0,
                "evidence_extraction": 5.0,
                "objection_handling": 5.0,
                "witness_control": 5.0,
                "overall": 5.0,
            },
        }

    # Map mentor scores to state scores schema
    scores = feedback.scores
    return {
        "mentor_feedback": {
            "summary": feedback.raw_json[:500] if feedback.raw_json else "",
            "improvements": feedback.improvements,
            "strengths": feedback.strengths,
            "consistency_notes": feedback.consistency_notes,
        },
        "scores": {
            "question_clarity": float(scores.get("clarity", 5)),
            "evidence_extraction": float(scores.get("evidence_use", 5)),
            "objection_handling": float(scores.get("professionalism", 5)),
            "witness_control": float(scores.get("strategy", 5)),
            "overall": float(scores.get("overall", 5)),
        },
    }


async def save_session(state: DepositionState) -> dict:
    """Persist transcript, scores, and session metadata.

    Stub: logs completion only. In a full deployment this writes
    to the transcript-store MCP server.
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
