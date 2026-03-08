"""Voice pipeline — orchestrates the full STT → Graph → TTS loop.

Bridges the WebSocket audio stream with the SessionManager's
turn-based graph execution. Handles barge-in interruption and
graceful text-only fallback.
"""

from __future__ import annotations

import base64

import structlog
from starlette.websockets import WebSocket

from src.api.session_manager import SessionManager
from src.voice.config import VoiceConfig
from src.voice.voice_session import VoiceSession, create_voice_session

logger = structlog.get_logger()


class VoiceNotConfiguredError(Exception):
    """Raised when voice mode is requested but API keys are missing."""


class VoicePipeline:
    """Orchestrates the full voice loop: STT → Graph → TTS.

    Coordinates audio input/output with the deposition graph via
    SessionManager. Supports barge-in (counsel interrupting witness)
    and text-only fallback.

    Attributes:
        session_manager: Manages the deposition graph lifecycle.
        voice_config: STT/TTS configuration.
    """

    def __init__(
        self,
        session_manager: SessionManager,
        voice_config: VoiceConfig,
    ) -> None:
        """Initialize the voice pipeline.

        Args:
            session_manager: SessionManager for graph turn execution.
            voice_config: Voice pipeline configuration.
        """
        self.session_manager = session_manager
        self.voice_config = voice_config
        self._voice_session: VoiceSession | None = None
        self._websocket: WebSocket | None = None
        self.is_witness_speaking: bool = False
        self.is_listening: bool = False
        self.current_turn: int = 0

    @property
    def session(self) -> VoiceSession | None:
        """Return the active voice session."""
        return self._voice_session

    def require_voice(self) -> None:
        """Verify that voice mode is available.

        Raises:
            VoiceNotConfiguredError: If DEEPGRAM_API_KEY or
                ELEVENLABS_API_KEY is missing.
        """
        if not self.voice_config.voice_enabled:
            raise VoiceNotConfiguredError(
                "Voice mode requires DEEPGRAM_API_KEY and "
                "ELEVENLABS_API_KEY. Use text mode or set the "
                "required environment variables."
            )

    async def start_session(
        self,
        websocket: WebSocket,
        session_id: str,
    ) -> None:
        """Initialize STT/TTS and bind to a deposition session.

        Args:
            websocket: Active WebSocket connection.
            session_id: Existing deposition session ID.

        Raises:
            VoiceNotConfiguredError: If voice mode is requested but
                API keys are missing and no text fallback is suitable.
        """
        self._websocket = websocket
        self._voice_session = create_voice_session(session_id, self.voice_config)
        self.is_listening = True
        self.current_turn = 0

        logger.info(
            "voice_pipeline_started",
            session_id=session_id,
            voice_mode=self._voice_session.is_voice_mode,
        )

        await self._send_status("listening")

    async def handle_audio_in(self, audio_chunk: bytes) -> None:
        """Feed raw audio to the STT stream.

        If the witness is currently speaking, triggers barge-in.

        Args:
            audio_chunk: Raw PCM audio bytes from the client.
        """
        if self._voice_session is None or not self._voice_session.is_voice_mode:
            return

        if self.is_witness_speaking:
            await self.handle_barge_in()

        stt = self._voice_session.stt_client
        if stt is not None:
            await stt.send_audio(audio_chunk)

    async def on_transcript_final(self, text: str) -> None:
        """Handle a final transcript from STT or text input.

        Executes a full turn: user text → graph → witness response → TTS.

        Args:
            text: The user's finalized utterance.
        """
        if not text.strip():
            return

        session = self._voice_session
        if session is None:
            return

        session_id = session.session_id
        self.is_listening = False
        await self._send_status("processing")

        # Send user transcript to client
        await self._send_transcript("user", text)

        logger.info(
            "voice_turn_start",
            session_id=session_id,
            user_text=text[:100],
            turn=self.current_turn,
        )

        # Run the graph turn via SessionManager
        try:
            result = await self.session_manager.run_turn(session_id, text)
        except Exception as exc:
            logger.error(
                "voice_turn_error",
                session_id=session_id,
                error=str(exc),
            )
            await self._send_error(f"Turn processing failed: {exc}")
            self.is_listening = True
            await self._send_status("listening")
            return

        self.current_turn = result.get("turn_count", self.current_turn + 1)

        # Handle objection if raised
        objection = result.get("objection")
        if objection:
            await self._send_objection(objection)
            # Synthesize objection audio
            await self._synthesize_and_send(
                objection.get("text", ""), speaker="counsel"
            )

        # Send witness response
        witness_text = result.get("witness_response", "")
        if witness_text:
            await self._send_transcript("witness", witness_text)
            await self._synthesize_and_send(witness_text, speaker="witness")

        # Check if session is complete
        status = result.get("session_status", "active")
        if status == "complete":
            # Send mentor feedback if available
            scores = result.get("scores")
            mentor = result.get("mentor_feedback")
            if scores or mentor:
                await self._send_mentor(scores, mentor)
            await self._send_status("complete")
            return

        # Resume listening
        self.is_listening = True
        await self._send_status("listening")

    async def handle_barge_in(self) -> None:
        """Handle user speaking while witness is still talking.

        Cancels the active TTS stream and resumes STT listening.
        Per voice-rules.md: objection > witness response > mentor.
        """
        if not self.is_witness_speaking:
            return

        logger.info(
            "voice_barge_in",
            session_id=(
                self._voice_session.session_id if self._voice_session else "unknown"
            ),
            turn=self.current_turn,
        )

        session = self._voice_session
        if session and session.tts_client:
            await session.tts_client.stop_stream()

        self.is_witness_speaking = False
        self.is_listening = True

    async def end_session(self) -> None:
        """Stop STT/TTS, trigger mentor feedback, clean up."""
        session = self._voice_session
        if session is None:
            return

        logger.info(
            "voice_pipeline_ending",
            session_id=session.session_id,
        )

        # Stop STT stream
        if session.stt_client:
            await session.stt_client.stop_stream()

        # Stop any active TTS
        if session.tts_client:
            await session.tts_client.stop_stream()

        self.is_witness_speaking = False
        self.is_listening = False
        session.is_active = False

        logger.info(
            "voice_pipeline_ended",
            session_id=session.session_id,
            turns=self.current_turn,
        )

        self._voice_session = None
        self._websocket = None

    async def _synthesize_and_send(self, text: str, speaker: str = "witness") -> None:
        """Synthesize text to audio and stream via WebSocket.

        Args:
            text: Text to convert to speech.
            speaker: Agent producing the speech (for voice selection).
        """
        session = self._voice_session
        if session is None or session.tts_client is None:
            return

        if not text.strip():
            return

        self.is_witness_speaking = True
        await self._send_status("speaking")

        # Switch TTS voice to match the speaker role
        voice_id = self.voice_config.voice_id_for_speaker(speaker)
        session.tts_client.set_voice(voice_id)

        try:
            async for chunk in session.tts_client.synthesize_stream(text):
                if not self.is_witness_speaking:
                    break
                await self._send_audio(chunk)
        except Exception as exc:
            logger.error(
                "voice_tts_error",
                error=str(exc),
                speaker=speaker,
            )
        finally:
            self.is_witness_speaking = False

    async def _send_audio(self, audio_bytes: bytes) -> None:
        """Send base64-encoded audio to the WebSocket client.

        Args:
            audio_bytes: Raw audio data.
        """
        if self._websocket is None:
            return
        encoded = base64.b64encode(audio_bytes).decode("ascii")
        await self._websocket.send_json(
            {
                "type": "audio",
                "data": encoded,
            }
        )

    async def _send_transcript(self, role: str, text: str) -> None:
        """Send a transcript entry to the WebSocket client.

        Args:
            role: Speaker role (user, witness, counsel).
            text: Transcript text.
        """
        if self._websocket is None:
            return
        await self._websocket.send_json(
            {
                "type": "transcript",
                "role": role,
                "text": text,
            }
        )

    async def _send_status(self, state: str) -> None:
        """Send a status update to the WebSocket client.

        Args:
            state: Pipeline state (listening, processing, speaking, complete).
        """
        if self._websocket is None:
            return
        await self._websocket.send_json(
            {
                "type": "status",
                "state": state,
            }
        )

    async def _send_objection(self, objection: dict) -> None:
        """Send an objection event to the WebSocket client.

        Args:
            objection: Objection details dict.
        """
        if self._websocket is None:
            return
        await self._websocket.send_json(
            {
                "type": "objection",
                "objection_type": objection.get("type", ""),
                "ruling": objection.get("ruling", ""),
                "text": objection.get("text", ""),
                "rule": objection.get("rule", ""),
            }
        )

    async def _send_mentor(
        self,
        scores: dict | None,
        feedback: dict | None,
    ) -> None:
        """Send mentor feedback to the WebSocket client.

        Args:
            scores: Scoring dimensions dict.
            feedback: Structured mentor feedback dict.
        """
        if self._websocket is None:
            return
        await self._websocket.send_json(
            {
                "type": "mentor",
                "feedback": {
                    "scores": scores,
                    "details": feedback,
                },
            }
        )

    async def _send_error(self, detail: str) -> None:
        """Send an error message to the WebSocket client.

        Args:
            detail: Human-readable error description.
        """
        if self._websocket is None:
            return
        await self._websocket.send_json(
            {
                "type": "error",
                "detail": detail,
            }
        )
