"""FastAPI gateway for the deposition simulator.

Exposes REST endpoints for session lifecycle management and a
WebSocket endpoint for voice/text duplex communication.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Literal

import structlog
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.api.session_manager import (
    SessionConflictError,
    SessionManager,
    SessionNotFoundError,
)
from src.voice.config import load_voice_config
from src.voice.websocket_handler import handle_websocket

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Pydantic request/response models
# ---------------------------------------------------------------------------


class SessionStartRequest(BaseModel):
    """Configuration for a new deposition session."""

    case_id: str = "default"
    difficulty: Literal["junior", "mid", "senior"] = "junior"
    max_turns: int = Field(default=10, ge=1, le=50)
    persona_id: str = "hostile_cfo"


class SessionStartResponse(BaseModel):
    """Returned after a session is created."""

    session_id: str
    greeting: str


class TurnRequest(BaseModel):
    """User's question or statement for the current turn."""

    user_text: str = Field(..., min_length=1)


class ObjectionInfo(BaseModel):
    """Details of an objection raised by opposing counsel."""

    text: str
    type: str = ""
    rule: str = ""
    confidence: float = 0.0


class TurnResponse(BaseModel):
    """Result of a single examination turn."""

    witness_response: str
    objection: ObjectionInfo | None = None
    turn_count: int
    session_status: str
    scores: dict[str, float] | None = None
    mentor_feedback: dict[str, Any] | None = None


class StatusResponse(BaseModel):
    """Current session metadata."""

    session_id: str
    status: str
    turn_count: int
    max_turns: int
    difficulty: str


class EndSessionResponse(BaseModel):
    """Mentor feedback returned when a session ends."""

    scores: dict[str, float] | None
    mentor_feedback: dict[str, Any] | None
    total_turns: int


class HealthResponse(BaseModel):
    """API health check response."""

    status: str
    model: str
    llm_base_url: str


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load env, create session manager + voice config. Shutdown: log."""
    load_dotenv()
    logger.info(
        "api_startup",
        host=os.environ.get("API_HOST", "0.0.0.0"),
        port=os.environ.get("API_PORT", "8080"),
    )
    app.state.session_manager = SessionManager()
    app.state.voice_config = load_voice_config()
    yield
    logger.info("api_shutdown")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Legal Deposition Simulator",
    description="Voice-first AI training tool for lawyers",
    version="0.1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


def get_session_manager(request: Request) -> SessionManager:
    """FastAPI dependency that provides the singleton SessionManager."""
    return request.app.state.session_manager


# ---------------------------------------------------------------------------
# Exception handlers — structured JSON for custom errors
# ---------------------------------------------------------------------------


@app.exception_handler(SessionConflictError)
async def handle_conflict(
    request: Request,
    exc: SessionConflictError,
) -> JSONResponse:
    """409 — a session is already active."""
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(SessionNotFoundError)
async def handle_not_found(
    request: Request,
    exc: SessionNotFoundError,
) -> JSONResponse:
    """404 — session ID not found or no active session."""
    return JSONResponse(status_code=404, content={"detail": str(exc)})


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return API status and configured model info."""
    return HealthResponse(
        status="ok",
        model=os.environ.get("LLM_MODEL", "qwen3.5-4b"),
        llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1"),
    )


@app.post(
    "/session/start",
    response_model=SessionStartResponse,
    status_code=201,
)
async def start_session(
    body: SessionStartRequest,
    sm: SessionManager = Depends(get_session_manager),
) -> SessionStartResponse:
    """Create a new deposition session.

    Returns the session ID and the witness's opening greeting.
    Only one session may be active at a time.
    """
    result = await sm.start_session(
        case_id=body.case_id,
        difficulty=body.difficulty,
        max_turns=body.max_turns,
        persona_id=body.persona_id,
    )
    return SessionStartResponse(**result)


@app.post(
    "/session/{session_id}/turn",
    response_model=TurnResponse,
)
async def run_turn(
    session_id: str,
    body: TurnRequest,
    sm: SessionManager = Depends(get_session_manager),
) -> TurnResponse:
    """Submit a question and receive the witness's response.

    If opposing counsel objects, the objection is included.
    When max_turns is reached, scores and mentor feedback are
    returned and the session completes automatically.
    """
    result = await sm.run_turn(session_id, body.user_text)

    objection = None
    if result.get("objection"):
        objection = ObjectionInfo(**result["objection"])

    return TurnResponse(
        witness_response=result["witness_response"],
        objection=objection,
        turn_count=result["turn_count"],
        session_status=result["session_status"],
        scores=result.get("scores"),
        mentor_feedback=result.get("mentor_feedback"),
    )


@app.get(
    "/session/{session_id}/status",
    response_model=StatusResponse,
)
async def get_status(
    session_id: str,
    sm: SessionManager = Depends(get_session_manager),
) -> StatusResponse:
    """Return current session state summary."""
    result = await sm.get_status(session_id)
    return StatusResponse(**result)


@app.post(
    "/session/{session_id}/end",
    response_model=EndSessionResponse,
)
async def end_session(
    session_id: str,
    sm: SessionManager = Depends(get_session_manager),
) -> EndSessionResponse:
    """End the session early and trigger mentor feedback.

    The mentor agent scores the session and provides structured
    improvement suggestions. The session is then saved and closed.
    """
    result = await sm.end_session(session_id)
    return EndSessionResponse(**result)


# ---------------------------------------------------------------------------
# WebSocket endpoint — voice/text duplex
# ---------------------------------------------------------------------------


@app.websocket("/session/{session_id}/voice")
async def voice_endpoint(
    websocket: WebSocket,
    session_id: str,
) -> None:
    """WebSocket endpoint for voice or text duplex communication.

    Requires an existing session (created via POST /session/start).
    Supports both voice (base64 audio) and text input modes.
    Falls back to text-only if voice API keys are not configured.
    """
    sm: SessionManager = websocket.app.state.session_manager
    try:
        sm._validate_session(session_id)
    except SessionNotFoundError:
        await websocket.close(code=4004, reason="Session not found")
        return

    await websocket.accept()
    vc = websocket.app.state.voice_config

    await handle_websocket(websocket, session_id, sm, vc)
