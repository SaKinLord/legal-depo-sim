"""Deepgram STT client — streaming and batch speech-to-text.

Wraps the Deepgram Nova-2 SDK (v6) for low-latency speech recognition.
All audio streams use WebSockets per voice-rules.md.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any, Callable

import structlog
from deepgram import DeepgramClient
from deepgram.core.events import EventType
from deepgram.listen.v1.types.listen_v1results import ListenV1Results
from deepgram.listen.v1.types.listen_v1utterance_end import ListenV1UtteranceEnd

from src.voice.config import VoiceConfig

logger = structlog.get_logger()


class DeepgramSTTClient:
    """Streaming and batch speech-to-text via Deepgram Nova-2.

    Attributes:
        config: Voice pipeline configuration.
    """

    def __init__(self, config: VoiceConfig) -> None:
        """Initialize the Deepgram STT client.

        Args:
            config: Voice pipeline configuration with API key.
        """
        config.require_stt()
        self.config = config
        self._client = DeepgramClient(api_key=config.deepgram_api_key)
        self._live_connection: Any = None
        self._transcript_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._on_transcript: Callable[[str, bool], None] | None = None
        self._on_utterance_end: Callable[[], None] | None = None
        logger.info("stt_client_initialized", model=config.stt_model)

    async def transcribe_audio(self, audio_bytes: bytes) -> str:
        """Transcribe pre-recorded audio (batch mode).

        Args:
            audio_bytes: Raw audio bytes (WAV, MP3, or supported format).

        Returns:
            Transcribed text, or empty string on transient error.

        Raises:
            PermissionError: On authentication failure.
        """
        try:
            response = await asyncio.to_thread(
                self._client.listen.v1.media.transcribe_file,
                request=audio_bytes,
                model=self.config.stt_model,
                language=self.config.stt_language,
                smart_format=True,
                punctuate=True,
            )
            transcript = (
                response.results.channels[0].alternatives[0].transcript
            )
            logger.info(
                "stt_batch_transcription",
                length=len(audio_bytes),
                transcript_length=len(transcript),
            )
            return transcript
        except Exception as exc:
            if _is_auth_error(exc):
                logger.error("stt_auth_error", error=str(exc))
                raise PermissionError(
                    "Deepgram authentication failed. Check DEEPGRAM_API_KEY."
                ) from exc
            logger.error("stt_transcription_error", error=str(exc))
            return ""

    async def start_stream(self) -> AsyncGenerator[dict[str, Any], None]:
        """Start a streaming transcription session.

        Yields:
            Dicts with keys: text (str), is_final (bool), speech_final (bool).

        Usage::

            async for event in client.start_stream():
                if event["is_final"]:
                    process(event["text"])
        """
        threshold = str(self.config.silence_threshold_ms)

        connection_iter = self._client.listen.v1.connect(
            model=self.config.stt_model,
            language=self.config.stt_language,
            sample_rate=str(self.config.stt_sample_rate),
            encoding="linear16",
            channels="1",
            smart_format="true",
            punctuate="true",
            interim_results="true",
            endpointing=threshold,
            utterance_end_ms=threshold,
            vad_events="true",
        )

        # The connect() iterator yields a V1SocketClient
        self._live_connection = next(connection_iter)
        connection = self._live_connection

        # Clear the queue for a fresh session
        while not self._transcript_queue.empty():
            self._transcript_queue.get_nowait()

        connection.on(EventType.MESSAGE, self._handle_message)
        connection.on(EventType.ERROR, self._handle_error)

        connection.start_listening()
        logger.info("stt_stream_started", model=self.config.stt_model)

        try:
            while True:
                try:
                    event = await asyncio.wait_for(
                        self._transcript_queue.get(), timeout=30.0
                    )
                    if event.get("_done"):
                        break
                    yield event

                    if self._on_transcript and event.get("text"):
                        self._on_transcript(
                            event["text"], event.get("is_final", False)
                        )
                    if self._on_utterance_end and event.get("utterance_end"):
                        self._on_utterance_end()

                except asyncio.TimeoutError:
                    continue
        finally:
            await self._close_connection()

    async def send_audio(self, audio_chunk: bytes) -> None:
        """Send an audio chunk to the active streaming session.

        Args:
            audio_chunk: Raw PCM audio bytes.
        """
        if self._live_connection is None:
            logger.warning("stt_send_audio_no_connection")
            return
        try:
            self._live_connection.send_media(audio_chunk)
        except Exception as exc:
            logger.error("stt_send_audio_error", error=str(exc))

    async def stop_stream(self) -> None:
        """Cleanly close the streaming session."""
        if self._live_connection is not None:
            await self._transcript_queue.put({"_done": True})
            await self._close_connection()
            logger.info("stt_stream_stopped")

    def on_transcript(self, callback: Callable[[str, bool], None]) -> None:
        """Register a callback for transcript events.

        Args:
            callback: Called with (text, is_final) on each transcript.
        """
        self._on_transcript = callback

    def on_utterance_end(self, callback: Callable[[], None]) -> None:
        """Register a callback for utterance end events.

        Args:
            callback: Called when silence is detected after speech.
        """
        self._on_utterance_end = callback

    def _handle_message(self, message: Any) -> None:
        """Handle an incoming message from the Deepgram WebSocket.

        Dispatches to transcript or utterance-end handling based on
        the message type.
        """
        if isinstance(message, ListenV1Results):
            self._handle_transcript(message)
        elif isinstance(message, ListenV1UtteranceEnd):
            self._handle_utterance_end_event()

    def _handle_transcript(self, result: ListenV1Results) -> None:
        """Handle incoming transcript from Deepgram WebSocket."""
        try:
            transcript = result.channel.alternatives[0].transcript
            is_final = result.is_final
            speech_final = getattr(result, "speech_final", False)

            if transcript:
                self._transcript_queue.put_nowait(
                    {
                        "text": transcript,
                        "is_final": is_final,
                        "speech_final": speech_final,
                    }
                )
        except (AttributeError, IndexError) as exc:
            logger.warning("stt_transcript_parse_error", error=str(exc))

    def _handle_utterance_end_event(self) -> None:
        """Handle utterance end event (silence detected)."""
        self._transcript_queue.put_nowait(
            {
                "text": "",
                "is_final": True,
                "speech_final": True,
                "utterance_end": True,
            }
        )

    def _handle_error(self, error: Any) -> None:
        """Handle Deepgram WebSocket error."""
        logger.error("stt_stream_error", error=str(error))

    async def _close_connection(self) -> None:
        """Close the live WebSocket connection."""
        if self._live_connection is not None:
            try:
                self._live_connection.send_close_stream()
            except Exception as exc:
                logger.warning("stt_close_error", error=str(exc))
            finally:
                self._live_connection = None


def _is_auth_error(exc: Exception) -> bool:
    """Check if an exception indicates an authentication failure."""
    msg = str(exc).lower()
    return any(
        keyword in msg
        for keyword in ("401", "unauthorized", "forbidden", "invalid api key")
    )
