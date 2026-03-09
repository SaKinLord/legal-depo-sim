"""WebSocket handler for voice and text deposition sessions.

Implements a JSON-framed protocol over WebSocket supporting both
voice (base64 audio) and text input. All audio is base64-encoded
per the project convention (JSON framing, not raw binary).

Protocol:
    Client → Server:
        {"type": "audio",     "data": "<base64>"}      — voice input
        {"type": "text",      "text": "..."}            — text fallback
        {"type": "control",   "action": "start"|"end"|"barge_in"}
        {"type": "keepalive"}                           — STT keepalive

    Server → Client:
        {"type": "audio",      "data": "<base64>"}     — voice output
        {"type": "transcript", "role": "...", "text": "..."}
        {"type": "status",     "state": "listening"|"processing"|"speaking"}
        {"type": "objection",  ...}
        {"type": "mentor",     "feedback": {...}}
        {"type": "error",      "detail": "..."}
"""

from __future__ import annotations

import base64

import structlog
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from src.api.session_manager import SessionManager, SessionNotFoundError
from src.voice.config import VoiceConfig, load_voice_config
from src.voice.pipeline import VoicePipeline

logger = structlog.get_logger()


async def handle_websocket(
    websocket: WebSocket,
    session_id: str,
    session_manager: SessionManager,
    voice_config: VoiceConfig | None = None,
) -> None:
    """Main WebSocket handler for a deposition voice session.

    Reads JSON messages from the client and dispatches to the
    VoicePipeline. Handles both voice and text input modes.

    Args:
        websocket: The accepted WebSocket connection.
        session_id: Existing deposition session ID.
        session_manager: SessionManager for graph execution.
        voice_config: Voice configuration (loaded from env if None).
    """
    if voice_config is None:
        voice_config = load_voice_config()

    pipeline = VoicePipeline(session_manager, voice_config)

    try:
        # Validate that the session exists
        session_manager._validate_session(session_id)
    except SessionNotFoundError:
        await websocket.send_json(
            {
                "type": "error",
                "detail": f"Session {session_id} not found or not active.",
            }
        )
        await websocket.close(code=4004, reason="Session not found")
        return

    # Start the voice pipeline
    await pipeline.start_session(websocket, session_id)

    logger.info(
        "websocket_session_started",
        session_id=session_id,
        voice_mode=pipeline.session.is_voice_mode if pipeline.session else False,
    )

    try:
        while True:
            message = await websocket.receive_json()
            await _dispatch_message(message, pipeline)
    except WebSocketDisconnect:
        logger.info(
            "websocket_disconnected",
            session_id=session_id,
        )
    except Exception as exc:
        logger.error(
            "websocket_error",
            session_id=session_id,
            error=str(exc),
        )
        if websocket.client_state == WebSocketState.CONNECTED:
            await websocket.send_json(
                {
                    "type": "error",
                    "detail": f"Internal error: {exc}",
                }
            )
    finally:
        await pipeline.end_session()
        logger.info(
            "websocket_session_cleaned_up",
            session_id=session_id,
        )


async def _dispatch_message(
    message: dict,
    pipeline: VoicePipeline,
) -> None:
    """Route an incoming WebSocket message to the correct handler.

    Args:
        message: Parsed JSON message from the client.
        pipeline: Active VoicePipeline for this session.
    """
    msg_type = message.get("type", "")

    if msg_type == "audio":
        await _handle_audio(message, pipeline)
    elif msg_type == "text":
        await _handle_text(message, pipeline)
    elif msg_type == "control":
        await _handle_control(message, pipeline)
    elif msg_type == "keepalive":
        await pipeline.handle_keepalive()
    else:
        logger.warning(
            "websocket_unknown_message_type",
            msg_type=msg_type,
        )


async def _handle_audio(
    message: dict,
    pipeline: VoicePipeline,
) -> None:
    """Process an audio input message.

    Args:
        message: Message with base64-encoded audio in "data" field.
        pipeline: Active VoicePipeline.
    """
    data = message.get("data", "")
    if not data:
        return

    try:
        audio_bytes = base64.b64decode(data)
    except Exception as exc:
        logger.warning("websocket_audio_decode_error", error=str(exc))
        return

    await pipeline.handle_audio_in(audio_bytes)


async def _handle_text(
    message: dict,
    pipeline: VoicePipeline,
) -> None:
    """Process a text input message (text-only fallback).

    Args:
        message: Message with user text in "text" field.
        pipeline: Active VoicePipeline.
    """
    text = message.get("text", "").strip()
    if not text:
        return

    await pipeline.on_transcript_final(text)


async def _handle_control(
    message: dict,
    pipeline: VoicePipeline,
) -> None:
    """Process a control message (start, end, barge_in).

    Args:
        message: Message with action in "action" field.
        pipeline: Active VoicePipeline.
    """
    action = message.get("action", "")

    if action == "start":
        logger.info("websocket_control_start")
    elif action == "end":
        await pipeline.end_session()
    elif action == "barge_in":
        await pipeline.handle_barge_in()
    else:
        logger.warning(
            "websocket_unknown_control_action",
            action=action,
        )
