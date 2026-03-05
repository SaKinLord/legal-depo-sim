"""Per-session voice state tracking.

Each WebSocket connection gets a VoiceSession that holds the STT/TTS
clients and tracks audio buffering state for that session.

STT/TTS client imports are deferred to avoid hard failures when
cloud SDK packages have incompatible versions. Voice is optional —
the system works text-only when API keys are not set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import structlog

from src.voice.config import VoiceConfig, VoiceConfigError

if TYPE_CHECKING:
    from src.voice.stt_client import DeepgramSTTClient
    from src.voice.tts_client import ElevenLabsTTSClient

logger = structlog.get_logger()


@dataclass
class VoiceSession:
    """Tracks per-session voice state.

    Attributes:
        session_id: Deposition session identifier.
        stt_client: Deepgram STT client (None in text-only mode).
        tts_client: ElevenLabs TTS client (None in text-only mode).
        is_active: Whether the voice session is currently running.
        started_at: UTC timestamp when the session began.
        turn_count: Number of voice turns processed.
        audio_buffer: Accumulates partial STT results before final.
        is_voice_mode: Whether full voice I/O is enabled.
    """

    session_id: str
    stt_client: Any = None
    tts_client: Any = None
    is_active: bool = False
    started_at: str = ""
    turn_count: int = 0
    audio_buffer: str = ""
    is_voice_mode: bool = False

    def reset_buffer(self) -> str:
        """Flush and return the accumulated audio buffer.

        Returns:
            The buffered text, cleared after return.
        """
        text = self.audio_buffer
        self.audio_buffer = ""
        return text

    def append_buffer(self, text: str) -> None:
        """Append interim transcript text to the audio buffer.

        Args:
            text: Partial transcript from STT.
        """
        if self.audio_buffer:
            self.audio_buffer += " " + text
        else:
            self.audio_buffer = text


def create_voice_session(
    session_id: str,
    voice_config: VoiceConfig,
) -> VoiceSession:
    """Factory to create a VoiceSession with appropriate clients.

    If voice is fully configured (both API keys present), creates
    STT and TTS clients. Otherwise creates a text-only session.

    Args:
        session_id: Deposition session identifier.
        voice_config: Voice pipeline configuration.

    Returns:
        VoiceSession ready for use.
    """
    stt_client = None
    tts_client = None
    is_voice = voice_config.voice_enabled

    if is_voice:
        from src.voice.stt_client import DeepgramSTTClient
        from src.voice.tts_client import ElevenLabsTTSClient

        stt_client = DeepgramSTTClient(voice_config)
        tts_client = ElevenLabsTTSClient(voice_config)
        logger.info(
            "voice_session_created",
            session_id=session_id,
            mode="voice",
        )
    else:
        logger.info(
            "voice_session_created",
            session_id=session_id,
            mode="text_only",
        )

    return VoiceSession(
        session_id=session_id,
        stt_client=stt_client,
        tts_client=tts_client,
        is_active=True,
        started_at=datetime.now(timezone.utc).isoformat(),
        is_voice_mode=is_voice,
    )
