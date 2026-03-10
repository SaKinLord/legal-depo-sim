"""Voice pipeline configuration.

All settings are read from environment variables with sensible defaults
for local development. Voice is OPTIONAL — the system works in text-only
mode when API keys are not set.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import structlog

logger = structlog.get_logger()


class VoiceConfigError(Exception):
    """Raised when voice configuration is invalid."""


@dataclass(frozen=True)
class VoiceConfig:
    """Configuration for the voice pipeline (STT + TTS).

    Attributes:
        deepgram_api_key: Deepgram API key for STT.
        elevenlabs_api_key: ElevenLabs API key for TTS.
        stt_model: Deepgram model identifier.
        stt_language: Language code for STT.
        stt_sample_rate: Audio sample rate in Hz.
        tts_model: ElevenLabs model identifier.
        tts_voice_id: Default ElevenLabs voice ID.
        tts_witness_voice_id: Voice for witness (neutral).
        tts_counsel_voice_id: Voice for opposing counsel (sharp).
        tts_mentor_voice_id: Voice for mentor feedback (calm).
        tts_output_format: Audio output format for TTS.
        silence_threshold_ms: Pause duration (ms) for endpointing.
    """

    deepgram_api_key: str = ""
    elevenlabs_api_key: str = ""
    stt_model: str = "nova-2"
    stt_language: str = "en-US"
    stt_sample_rate: int = 16000
    tts_model: str = "eleven_turbo_v2"
    tts_voice_id: str = "cjVigY5qzO86Huf0OWal"
    tts_witness_voice_id: str = "cjVigY5qzO86Huf0OWal"
    tts_counsel_voice_id: str = "pNInz6obpgDQGcFmaJgB"
    tts_mentor_voice_id: str = "JBFqnCBsd6RMkjVDRZzb"
    tts_output_format: str = "mp3_44100_128"
    silence_threshold_ms: int = 1500
    stt_keywords: tuple[str, ...] = (
        "Meridian",
        "Meridian Industries",
        "colleague",
        "board",
        "deposition",
        "objection",
        "hearsay",
        "plaintiff",
        "defendant",
        "exhibit",
        "testimony",
        "counsel",
        "stipulate",
    )

    @property
    def stt_enabled(self) -> bool:
        """Whether STT is available (API key configured)."""
        return bool(self.deepgram_api_key)

    @property
    def tts_enabled(self) -> bool:
        """Whether TTS is available (API key configured)."""
        return bool(self.elevenlabs_api_key)

    @property
    def voice_enabled(self) -> bool:
        """Whether full voice mode is available."""
        return self.stt_enabled and self.tts_enabled

    def require_stt(self) -> None:
        """Raise if STT API key is missing.

        Raises:
            VoiceConfigError: When DEEPGRAM_API_KEY is not set.
        """
        if not self.stt_enabled:
            raise VoiceConfigError(
                "DEEPGRAM_API_KEY is required for speech-to-text. "
                "Set it in your .env file or environment variables."
            )

    def require_tts(self) -> None:
        """Raise if TTS API key is missing.

        Raises:
            VoiceConfigError: When ELEVENLABS_API_KEY is not set.
        """
        if not self.tts_enabled:
            raise VoiceConfigError(
                "ELEVENLABS_API_KEY is required for text-to-speech. "
                "Set it in your .env file or environment variables."
            )

    def voice_id_for_speaker(self, speaker: str) -> str:
        """Return the TTS voice ID for a given speaker role.

        Args:
            speaker: One of "witness", "counsel", or "mentor".

        Returns:
            ElevenLabs voice ID string.
        """
        mapping = {
            "witness": self.tts_witness_voice_id,
            "counsel": self.tts_counsel_voice_id,
            "mentor": self.tts_mentor_voice_id,
        }
        return mapping.get(speaker, self.tts_voice_id)

    def require_voice(self) -> None:
        """Raise if either voice API key is missing.

        Raises:
            VoiceConfigError: When any required key is not set.
        """
        self.require_stt()
        self.require_tts()


def load_voice_config() -> VoiceConfig:
    """Load voice configuration from environment variables.

    Returns:
        VoiceConfig with values from env vars and defaults.
    """
    config = VoiceConfig(
        deepgram_api_key=os.environ.get("DEEPGRAM_API_KEY", ""),
        elevenlabs_api_key=os.environ.get("ELEVENLABS_API_KEY", ""),
        stt_model=os.environ.get("STT_MODEL", "nova-2"),
        stt_language=os.environ.get("STT_LANGUAGE", "en-US"),
        stt_sample_rate=int(os.environ.get("STT_SAMPLE_RATE", "16000")),
        tts_model=os.environ.get("TTS_MODEL", "eleven_turbo_v2"),
        tts_voice_id=os.environ.get("TTS_VOICE_ID", "cjVigY5qzO86Huf0OWal"),
        tts_witness_voice_id=os.environ.get(
            "TTS_VOICE_WITNESS", "cjVigY5qzO86Huf0OWal"
        ),
        tts_counsel_voice_id=os.environ.get(
            "TTS_VOICE_COUNSEL", "pNInz6obpgDQGcFmaJgB"
        ),
        tts_mentor_voice_id=os.environ.get("TTS_VOICE_MENTOR", "JBFqnCBsd6RMkjVDRZzb"),
        tts_output_format=os.environ.get("TTS_OUTPUT_FORMAT", "mp3_44100_128"),
        silence_threshold_ms=int(os.environ.get("SILENCE_THRESHOLD_MS", "1500")),
        stt_keywords=tuple(
            kw.strip()
            for kw in os.environ.get("STT_KEYWORDS", "").split(",")
            if kw.strip()
        )
        or VoiceConfig.stt_keywords,
    )

    if config.voice_enabled:
        logger.info(
            "voice_config_loaded",
            stt_model=config.stt_model,
            tts_model=config.tts_model,
            voice_enabled=True,
        )
    else:
        logger.info(
            "voice_config_loaded",
            voice_enabled=False,
            stt_available=config.stt_enabled,
            tts_available=config.tts_enabled,
        )

    return config
