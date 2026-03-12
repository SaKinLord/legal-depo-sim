"""ElevenLabs TTS client — streaming and batch text-to-speech.

Wraps the ElevenLabs Turbo v2 API for low-latency speech synthesis
with support for three distinct voice profiles (witness, counsel, mentor).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator

import structlog
from elevenlabs import ElevenLabs
from elevenlabs.core import ApiError

from src.voice.config import VoiceConfig

logger = structlog.get_logger()

# Retry configuration for rate-limit handling
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 0.5


class ElevenLabsTTSClient:
    """Text-to-speech via ElevenLabs Turbo v2.

    Supports both batch and streaming synthesis with multiple
    voice profiles for different agents.

    Attributes:
        config: Voice pipeline configuration.
    """

    def __init__(self, config: VoiceConfig) -> None:
        """Initialize the ElevenLabs TTS client.

        Args:
            config: Voice pipeline configuration with API key.
        """
        config.require_tts()
        self.config = config
        self._client = ElevenLabs(api_key=config.elevenlabs_api_key)
        self._voice_id = config.tts_voice_id
        self._active_stream: AsyncGenerator[bytes, None] | None = None
        self._stream_cancelled = False
        logger.info(
            "tts_client_initialized",
            model=config.tts_model,
            voice_id=self._voice_id,
        )

    async def synthesize(self, text: str) -> bytes:
        """Convert text to audio bytes (batch mode).

        Args:
            text: Text to synthesize.

        Returns:
            Audio bytes in the configured output format.

        Raises:
            PermissionError: On authentication failure.
            RuntimeError: After exhausting retries.
        """
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                audio = await asyncio.to_thread(self._generate_audio, text)
                logger.info(
                    "tts_synthesize",
                    text_length=len(text),
                    audio_length=len(audio),
                    voice_id=self._voice_id,
                )
                return audio
            except ApiError as exc:
                if exc.status_code == 401:
                    logger.error("tts_auth_error")
                    raise PermissionError(
                        "ElevenLabs authentication failed. Check ELEVENLABS_API_KEY."
                    ) from exc
                if exc.status_code == 429:
                    delay = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
                    logger.warning(
                        "tts_rate_limited",
                        attempt=attempt,
                        retry_delay=delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                logger.error(
                    "tts_api_error",
                    status=exc.status_code,
                    error=str(exc),
                )
                raise RuntimeError(f"ElevenLabs API error: {exc}") from exc
            except Exception as exc:
                logger.error("tts_synthesize_error", error=str(exc))
                raise RuntimeError(f"TTS synthesis failed: {exc}") from exc

        raise RuntimeError(f"TTS synthesis failed after {_MAX_RETRIES} retries")

    async def synthesize_stream(self, text: str) -> AsyncGenerator[bytes, None]:
        """Stream audio bytes for low-latency playback.

        Args:
            text: Text to synthesize.

        Yields:
            Audio byte chunks as they become available.
        """
        self._stream_cancelled = False

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                queue: asyncio.Queue[bytes | None] = asyncio.Queue()
                loop = asyncio.get_running_loop()
                future = loop.run_in_executor(
                    None,
                    self._feed_audio_to_queue,
                    text,
                    queue,
                    loop,
                )
                logger.info(
                    "tts_stream_started",
                    text_length=len(text),
                    voice_id=self._voice_id,
                )

                while True:
                    chunk = await queue.get()
                    if chunk is None:
                        break
                    if self._stream_cancelled:
                        logger.info("tts_stream_cancelled")
                        return
                    yield chunk

                # Re-raise any exception from the producer thread
                if future.done() and future.exception():
                    raise future.exception()  # type: ignore[misc]

                return
            except ApiError as exc:
                if exc.status_code == 401:
                    logger.error("tts_auth_error")
                    raise PermissionError(
                        "ElevenLabs authentication failed. Check ELEVENLABS_API_KEY."
                    ) from exc
                if exc.status_code == 429 and attempt < _MAX_RETRIES:
                    delay = _RETRY_BASE_DELAY * (2 ** (attempt - 1))
                    logger.warning(
                        "tts_stream_rate_limited",
                        attempt=attempt,
                        retry_delay=delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise RuntimeError(f"ElevenLabs API error: {exc}") from exc

    async def stop_stream(self) -> None:
        """Cancel the active TTS stream (barge-in support)."""
        self._stream_cancelled = True
        logger.info("tts_stream_stop_requested")

    def set_voice(self, voice_id: str) -> None:
        """Switch to a different voice profile.

        Args:
            voice_id: ElevenLabs voice ID (for witness, counsel, or mentor).
        """
        self._voice_id = voice_id
        logger.info("tts_voice_changed", voice_id=voice_id)

    async def get_available_voices(self) -> list[dict[str, str]]:
        """List available ElevenLabs voices.

        Returns:
            List of dicts with voice_id and name.
        """
        try:
            response = await asyncio.to_thread(self._client.voices.get_all)
            voices = [{"voice_id": v.voice_id, "name": v.name} for v in response.voices]
            logger.info("tts_voices_listed", count=len(voices))
            return voices
        except Exception as exc:
            logger.error("tts_list_voices_error", error=str(exc))
            return []

    def _generate_audio(self, text: str) -> bytes:
        """Synchronous batch audio generation (runs in thread)."""
        response = self._client.text_to_speech.convert(
            voice_id=self._voice_id,
            text=text,
            model_id=self.config.tts_model,
            output_format=self.config.tts_output_format,
        )
        # response is an iterator of bytes
        return b"".join(response)

    def _feed_audio_to_queue(
        self,
        text: str,
        queue: asyncio.Queue[bytes | None],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Synchronous producer: stream audio chunks into an async queue.

        Runs in a background thread. Each chunk is enqueued as it arrives
        from the ElevenLabs API so the async consumer can yield immediately.
        """
        try:
            response = self._client.text_to_speech.convert(
                voice_id=self._voice_id,
                text=text,
                model_id=self.config.tts_model,
                output_format=self.config.tts_output_format,
            )
            for chunk in response:
                loop.call_soon_threadsafe(queue.put_nowait, chunk)
        except Exception:
            logger.exception("tts_stream_producer_error")
            raise
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)
