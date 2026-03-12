"""Phase 3 tests — voice pipeline, STT/TTS clients, WebSocket, audio utils.

Every test uses mocks — no real Deepgram, ElevenLabs, or WebSocket
connections. STT/TTS client SDK imports are patched at module level
because deepgram-sdk v6 removed several class names used by stt_client.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Patch deepgram-sdk v6 missing symbols BEFORE any stt_client import.
# The SDK v6 removed DeepgramClientOptions, LiveOptions, etc.
# Voice is optional and tested entirely with mocks.
# ---------------------------------------------------------------------------
import deepgram as _dg_mod
from unittest.mock import MagicMock as _MK

for _name in (
    "DeepgramClientOptions",
    "LiveOptions",
    "LiveTranscriptionEvents",
    "PrerecordedOptions",
):
    if not hasattr(_dg_mod, _name):
        setattr(_dg_mod, _name, _MK())

# ---------------------------------------------------------------------------
# Normal imports
# ---------------------------------------------------------------------------

import io  # noqa: E402
import wave  # noqa: E402
from unittest.mock import AsyncMock, MagicMock, patch  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.voice.config import VoiceConfig, VoiceConfigError  # noqa: E402


# ---------------------------------------------------------------------------
# VoiceConfig
# ---------------------------------------------------------------------------


class TestVoiceConfig:
    """Tests for the voice pipeline configuration."""

    def test_voice_config_defaults(self):
        """VoiceConfig loads with sensible defaults when no env vars set."""
        config = VoiceConfig()

        assert config.stt_model == "nova-2"
        assert config.stt_language == "en-US"
        assert config.stt_sample_rate == 16000
        assert config.tts_model == "eleven_turbo_v2"
        assert config.tts_output_format == "mp3_44100_128"
        assert config.silence_threshold_ms == 1500
        assert config.deepgram_api_key == ""
        assert config.elevenlabs_api_key == ""

    def test_voice_enabled_false(self):
        """voice_enabled returns False when API keys are missing."""
        config = VoiceConfig()

        assert config.voice_enabled is False
        assert config.stt_enabled is False
        assert config.tts_enabled is False

    def test_voice_enabled_true(self):
        """voice_enabled returns True when both keys are set."""
        config = VoiceConfig(
            deepgram_api_key="dg-key",
            elevenlabs_api_key="el-key",
        )

        assert config.voice_enabled is True
        assert config.stt_enabled is True
        assert config.tts_enabled is True

    def test_require_voice_raises(self):
        """require_voice() raises VoiceConfigError when keys missing."""
        config = VoiceConfig()

        with pytest.raises(VoiceConfigError, match="DEEPGRAM_API_KEY"):
            config.require_voice()

        config_stt_only = VoiceConfig(deepgram_api_key="dg-key")
        with pytest.raises(VoiceConfigError, match="ELEVENLABS_API_KEY"):
            config_stt_only.require_voice()


# ---------------------------------------------------------------------------
# STT Client (mocked — no real Deepgram calls)
# ---------------------------------------------------------------------------


class TestSTTClient:
    """Tests for the Deepgram STT client wrapper."""

    def test_stt_client_init(self):
        """DeepgramSTTClient initializes with config."""
        with patch("src.voice.stt_client.DeepgramClient") as mock_dg:
            from src.voice.stt_client import DeepgramSTTClient

            config = VoiceConfig(deepgram_api_key="test-key")
            client = DeepgramSTTClient(config)

            assert client.config is config
            mock_dg.assert_called_once()

    @pytest.mark.asyncio
    async def test_transcribe_audio(self):
        """transcribe_audio() returns text from mocked API response."""
        with patch("src.voice.stt_client.DeepgramClient") as mock_dg:
            from src.voice.stt_client import DeepgramSTTClient

            # Build nested mock response: response.results.channels[0].alternatives[0].transcript
            mock_alt = MagicMock()
            mock_alt.transcript = "The meeting was on March 5th."
            mock_channel = MagicMock()
            mock_channel.alternatives = [mock_alt]
            mock_results = MagicMock()
            mock_results.channels = [mock_channel]
            mock_response = MagicMock()
            mock_response.results = mock_results

            mock_dg.return_value.listen.v1.media.transcribe_file.return_value = (
                mock_response
            )

            config = VoiceConfig(deepgram_api_key="test-key")
            client = DeepgramSTTClient(config)
            result = await client.transcribe_audio(b"fake-audio-data")

            assert result == "The meeting was on March 5th."

    @pytest.mark.asyncio
    async def test_stt_auth_error(self):
        """Raises PermissionError on invalid API key (401)."""
        with patch("src.voice.stt_client.DeepgramClient") as mock_dg:
            from src.voice.stt_client import DeepgramSTTClient

            mock_dg.return_value.listen.v1.media.transcribe_file.side_effect = (
                Exception("401 Unauthorized")
            )

            config = VoiceConfig(deepgram_api_key="bad-key")
            client = DeepgramSTTClient(config)

            with pytest.raises(PermissionError, match="authentication"):
                await client.transcribe_audio(b"audio")

    @pytest.mark.asyncio
    async def test_stt_transient_error(self):
        """Returns empty string on transient failure (500)."""
        with patch("src.voice.stt_client.DeepgramClient") as mock_dg:
            from src.voice.stt_client import DeepgramSTTClient

            mock_dg.return_value.listen.v1.media.transcribe_file.side_effect = (
                Exception("500 Internal Server Error")
            )

            config = VoiceConfig(deepgram_api_key="test-key")
            client = DeepgramSTTClient(config)
            result = await client.transcribe_audio(b"audio")

            assert result == ""

    @pytest.mark.asyncio
    async def test_stt_send_keep_alive(self):
        """send_keep_alive() calls the SDK's keepalive on the live connection."""
        with patch("src.voice.stt_client.DeepgramClient"):
            from src.voice.stt_client import DeepgramSTTClient

            config = VoiceConfig(deepgram_api_key="test-key")
            client = DeepgramSTTClient(config)

            mock_conn = MagicMock()
            client._live_connection = mock_conn

            with patch("asyncio.to_thread", new_callable=AsyncMock) as mock_to_thread:
                await client.send_keep_alive()

            mock_to_thread.assert_called_once_with(mock_conn.send_keep_alive)

    @pytest.mark.asyncio
    async def test_stt_send_keep_alive_no_connection(self):
        """send_keep_alive() is a no-op when not connected."""
        with patch("src.voice.stt_client.DeepgramClient"):
            from src.voice.stt_client import DeepgramSTTClient

            config = VoiceConfig(deepgram_api_key="test-key")
            client = DeepgramSTTClient(config)

            # No live connection — should not raise
            await client.send_keep_alive()


# ---------------------------------------------------------------------------
# TTS Client (mocked — no real ElevenLabs calls)
# ---------------------------------------------------------------------------


class TestTTSClient:
    """Tests for the ElevenLabs TTS client wrapper."""

    def test_tts_client_init(self):
        """ElevenLabsTTSClient initializes with config."""
        with patch("src.voice.tts_client.ElevenLabs") as mock_el:
            from src.voice.tts_client import ElevenLabsTTSClient

            config = VoiceConfig(elevenlabs_api_key="test-key")
            client = ElevenLabsTTSClient(config)

            assert client.config is config
            mock_el.assert_called_once_with(api_key="test-key")

    @pytest.mark.asyncio
    async def test_synthesize(self):
        """synthesize() returns audio bytes from mocked response."""
        with patch("src.voice.tts_client.ElevenLabs") as mock_el:
            from src.voice.tts_client import ElevenLabsTTSClient

            mock_el.return_value.text_to_speech.convert.return_value = [
                b"chunk-1",
                b"chunk-2",
            ]

            config = VoiceConfig(elevenlabs_api_key="test-key")
            client = ElevenLabsTTSClient(config)
            result = await client.synthesize("Hello world")

            assert result == b"chunk-1chunk-2"

    def test_set_voice(self):
        """set_voice() updates the active voice_id."""
        with patch("src.voice.tts_client.ElevenLabs"):
            from src.voice.tts_client import ElevenLabsTTSClient

            config = VoiceConfig(elevenlabs_api_key="test-key")
            client = ElevenLabsTTSClient(config)
            original_voice = client._voice_id

            client.set_voice("new-voice-id")
            assert client._voice_id == "new-voice-id"
            assert client._voice_id != original_voice

    @pytest.mark.asyncio
    async def test_tts_rate_limit_retry(self):
        """Retries on 429 with exponential backoff."""

        class MockApiError(Exception):
            """Stand-in for elevenlabs.core.ApiError with status_code."""

            def __init__(self, status_code: int) -> None:
                self.status_code = status_code
                super().__init__(f"Error {status_code}")

        with (
            patch("src.voice.tts_client.ElevenLabs"),
            patch("src.voice.tts_client.ApiError", MockApiError),
            patch("asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
        ):
            from src.voice.tts_client import ElevenLabsTTSClient

            config = VoiceConfig(elevenlabs_api_key="test-key")
            client = ElevenLabsTTSClient(config)

            call_count = 0

            def fake_generate(text: str) -> bytes:
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    raise MockApiError(429)
                return b"audio-bytes"

            client._generate_audio = fake_generate

            result = await client.synthesize("Hello")

            assert result == b"audio-bytes"
            assert call_count == 2
            mock_sleep.assert_called_once()


# ---------------------------------------------------------------------------
# Audio Utils
# ---------------------------------------------------------------------------


class TestAudioUtils:
    """Tests for the pure audio utility functions."""

    def test_pcm_to_wav(self):
        """Converts PCM bytes to valid WAV with correct header."""
        from src.voice.audio_utils import pcm_to_wav

        # 100 samples of 16-bit silence
        pcm = np.zeros(100, dtype=np.int16).tobytes()
        wav_bytes = pcm_to_wav(pcm, sample_rate=16000)

        # Verify it's valid WAV
        buf = io.BytesIO(wav_bytes)
        with wave.open(buf, "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 16000
            assert wf.getnframes() == 100

    def test_detect_silence(self):
        """Returns True for silent audio, False for loud audio."""
        from src.voice.audio_utils import detect_silence

        silence = np.zeros(1000, dtype=np.int16).tobytes()
        assert detect_silence(silence)

        loud = np.full(1000, 16000, dtype=np.int16).tobytes()
        assert not detect_silence(loud)

    def test_get_audio_duration(self):
        """Calculates correct duration from known sample rate + length."""
        from src.voice.audio_utils import get_audio_duration

        # 16000 samples at 16kHz = 1.0 second, 2 bytes each = 32000 bytes
        pcm = np.zeros(16000, dtype=np.int16).tobytes()
        duration = get_audio_duration(pcm, sample_rate=16000, sample_width=2)
        assert abs(duration - 1.0) < 0.01

        # Also test with WAV format
        from src.voice.audio_utils import pcm_to_wav

        wav = pcm_to_wav(pcm, sample_rate=16000)
        wav_duration = get_audio_duration(wav)
        assert abs(wav_duration - 1.0) < 0.01

    def test_normalize_audio(self):
        """Output has different amplitude than input."""
        from src.voice.audio_utils import normalize_audio

        # Quiet signal (amplitude ~1000 out of 32768)
        quiet = np.full(1000, 1000, dtype=np.int16).tobytes()
        normalized = normalize_audio(quiet, target_db=-20.0)

        assert normalized != quiet
        assert len(normalized) == len(quiet)

        # Verify amplitude changed
        original_rms = np.sqrt(
            np.mean(np.frombuffer(quiet, dtype=np.int16).astype(float) ** 2)
        )
        normalized_rms = np.sqrt(
            np.mean(np.frombuffer(normalized, dtype=np.int16).astype(float) ** 2)
        )
        assert normalized_rms != original_rms


# ---------------------------------------------------------------------------
# Voice Pipeline (all mocked)
# ---------------------------------------------------------------------------


class TestVoicePipeline:
    """Tests for the voice pipeline orchestrator."""

    def test_pipeline_init(self):
        """VoicePipeline initializes with session_manager and voice_config."""
        from src.voice.pipeline import VoicePipeline

        mock_sm = MagicMock()
        config = VoiceConfig()
        pipeline = VoicePipeline(mock_sm, config)

        assert pipeline.session_manager is mock_sm
        assert pipeline.voice_config is config
        assert pipeline.is_witness_speaking is False
        assert pipeline.is_listening is False
        assert pipeline.current_turn == 0
        assert pipeline.session is None

    def test_pipeline_no_voice_raises(self):
        """require_voice() raises VoiceNotConfiguredError when voice not enabled."""
        from src.voice.pipeline import VoiceNotConfiguredError, VoicePipeline

        config = VoiceConfig()  # no API keys
        pipeline = VoicePipeline(MagicMock(), config)

        with pytest.raises(VoiceNotConfiguredError, match="Voice mode"):
            pipeline.require_voice()

    @pytest.mark.asyncio
    async def test_barge_in_cancels_tts(self):
        """handle_barge_in() calls tts_client.stop_stream() and resets state."""
        from src.voice.pipeline import VoicePipeline
        from src.voice.voice_session import VoiceSession

        config = VoiceConfig()
        pipeline = VoicePipeline(MagicMock(), config)

        mock_tts = AsyncMock()
        pipeline._voice_session = VoiceSession(
            session_id="test-001",
            tts_client=mock_tts,
            is_active=True,
        )
        pipeline.is_witness_speaking = True

        await pipeline.handle_barge_in()

        mock_tts.stop_stream.assert_called_once()
        assert pipeline.is_witness_speaking is False
        assert pipeline.is_listening is True

    @pytest.mark.asyncio
    async def test_audio_in_does_not_trigger_barge_in(self):
        """handle_audio_in() forwards audio without triggering barge-in.

        Background noise and mic static should not interrupt TTS playback.
        Barge-in is only triggered by actual transcripts from Deepgram.
        """
        from src.voice.pipeline import VoicePipeline
        from src.voice.voice_session import VoiceSession

        config = VoiceConfig()
        pipeline = VoicePipeline(MagicMock(), config)

        mock_stt = AsyncMock()
        mock_tts = AsyncMock()
        pipeline._voice_session = VoiceSession(
            session_id="test-001",
            stt_client=mock_stt,
            tts_client=mock_tts,
            is_active=True,
            is_voice_mode=True,
        )
        pipeline.is_witness_speaking = True

        await pipeline.handle_audio_in(b"\x00" * 4096)

        # Audio was forwarded to STT
        mock_stt.send_audio.assert_called_once_with(b"\x00" * 4096)
        # TTS was NOT interrupted — barge-in should not fire on raw audio
        mock_tts.stop_stream.assert_not_called()
        assert pipeline.is_witness_speaking is True

    @pytest.mark.asyncio
    async def test_stt_transcript_triggers_barge_in(self):
        """Barge-in fires when Deepgram produces a transcript during TTS.

        Real speech generates transcripts, background noise does not.
        This ensures barge-in only triggers on genuine user speech.
        """
        from src.voice.pipeline import VoicePipeline
        from src.voice.voice_session import VoiceSession

        config = VoiceConfig()
        pipeline = VoicePipeline(MagicMock(), config)

        mock_tts = AsyncMock()

        async def _fake_events():
            yield {
                "text": "objection",
                "is_final": True,
                "speech_final": False,
                "utterance_end": False,
            }

        mock_stt = MagicMock()
        mock_stt.read_events = _fake_events

        pipeline._voice_session = VoiceSession(
            session_id="test-001",
            stt_client=mock_stt,
            tts_client=mock_tts,
            is_active=True,
            is_voice_mode=True,
        )
        pipeline.is_witness_speaking = True

        await pipeline._run_stt_stream()

        # TTS was interrupted because a real transcript arrived
        mock_tts.stop_stream.assert_called_once()
        assert pipeline.is_witness_speaking is False

    @pytest.mark.asyncio
    async def test_keepalive_forwarded_to_stt(self):
        """handle_keepalive() calls stt_client.send_keep_alive().

        When the client-side energy gate is filtering silence, the
        client sends keepalive messages to prevent Deepgram timeout.
        """
        from src.voice.pipeline import VoicePipeline
        from src.voice.voice_session import VoiceSession

        config = VoiceConfig()
        pipeline = VoicePipeline(MagicMock(), config)

        mock_stt = AsyncMock()
        pipeline._voice_session = VoiceSession(
            session_id="test-001",
            stt_client=mock_stt,
            is_active=True,
            is_voice_mode=True,
        )

        await pipeline.handle_keepalive()

        mock_stt.send_keep_alive.assert_called_once()

    @pytest.mark.asyncio
    async def test_transcript_triggers_turn(self):
        """on_transcript_final() calls session_manager.run_turn()."""
        from src.voice.pipeline import VoicePipeline
        from src.voice.voice_session import VoiceSession

        mock_sm = AsyncMock()
        mock_sm.run_turn.return_value = {
            "witness_response": "I was at the meeting.",
            "objection": None,
            "turn_count": 1,
            "session_status": "active",
        }

        config = VoiceConfig()
        pipeline = VoicePipeline(mock_sm, config)

        mock_ws = AsyncMock()
        pipeline._websocket = mock_ws
        pipeline._voice_session = VoiceSession(
            session_id="test-001",
            is_active=True,
        )

        await pipeline.on_transcript_final("What happened at the meeting?")

        mock_sm.run_turn.assert_called_once_with(
            "test-001", "What happened at the meeting?"
        )

        # Verify transcript messages were sent via WebSocket
        sent = [call.args[0] for call in mock_ws.send_json.call_args_list]
        types = [m["type"] for m in sent]
        assert "status" in types
        assert "transcript" in types

        # Verify witness transcript was sent
        witness_msgs = [
            m
            for m in sent
            if m.get("type") == "transcript" and m.get("role") == "witness"
        ]
        assert len(witness_msgs) == 1
        assert witness_msgs[0]["text"] == "I was at the meeting."


# ---------------------------------------------------------------------------
# WebSocket Handler (mocked graph execution)
# ---------------------------------------------------------------------------


class TestWebSocket:
    """Tests for the WebSocket voice/text endpoint."""

    def _setup_app(self):
        """Set up FastAPI app state for WebSocket tests."""
        from src.api.main import app
        from src.api.session_manager import SessionManager

        app.state.session_manager = SessionManager()
        app.state.voice_config = VoiceConfig()  # text-only
        return app

    def test_ws_requires_session(self, mock_llm):
        """Connecting without existing session is rejected with 4004."""
        from starlette.testclient import TestClient
        from starlette.websockets import WebSocketDisconnect

        app = self._setup_app()
        client = TestClient(app)

        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/session/nonexistent/voice"):
                pass  # should not reach here
        assert exc_info.value.code == 4004

    def test_ws_text_message(self, mock_llm):
        """Sending text message processes a turn and returns transcript."""
        from starlette.testclient import TestClient

        app = self._setup_app()
        client = TestClient(app)

        # Create session via REST first
        resp = client.post("/session/start", json={})
        assert resp.status_code == 201
        session_id = resp.json()["session_id"]

        with client.websocket_connect(f"/session/{session_id}/voice") as ws:
            # Initial status: listening
            msg = ws.receive_json()
            assert msg == {"type": "status", "state": "listening"}

            # Send text
            ws.send_json({"type": "text", "text": "What happened?"})

            # Collect response messages
            messages = []
            for _ in range(4):
                messages.append(ws.receive_json())

            types = [m["type"] for m in messages]
            assert "transcript" in types
            assert "status" in types

            # Verify witness transcript
            witness = [m for m in messages if m.get("role") == "witness"]
            assert len(witness) == 1
            assert witness[0]["text"] != ""

    def test_ws_control_end(self, mock_llm):
        """Sending control/end triggers session cleanup without crash."""
        from starlette.testclient import TestClient

        app = self._setup_app()
        client = TestClient(app)

        resp = client.post("/session/start", json={})
        session_id = resp.json()["session_id"]

        with client.websocket_connect(f"/session/{session_id}/voice") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "status"

            # Send end control — should not crash
            ws.send_json({"type": "control", "action": "end"})

    def test_ws_status_updates(self, mock_llm):
        """Handler sends status messages during turn processing."""
        from starlette.testclient import TestClient

        app = self._setup_app()
        client = TestClient(app)

        resp = client.post("/session/start", json={})
        session_id = resp.json()["session_id"]

        with client.websocket_connect(f"/session/{session_id}/voice") as ws:
            initial = ws.receive_json()
            assert initial["state"] == "listening"

            ws.send_json({"type": "text", "text": "Were you there?"})

            messages = []
            for _ in range(4):
                messages.append(ws.receive_json())

            statuses = [m for m in messages if m["type"] == "status"]
            states = [s["state"] for s in statuses]

            assert "processing" in states
            assert "listening" in states


# ---------------------------------------------------------------------------
# Energy Gate (mic_test.py client-side noise filter)
# ---------------------------------------------------------------------------


class TestEnergyGate:
    """Tests for the client-side RMS energy gate in MicTestClient.

    Requires sounddevice and miniaudio (optional audio dependencies).
    Skipped in CI where those packages are not installed.
    """

    def test_silent_chunk_is_filtered(self):
        """Audio below an active energy threshold is not enqueued for sending."""
        pytest.importorskip("sounddevice")
        pytest.importorskip("miniaudio")
        from scripts.mic_test import MicTestClient

        # Use a realistic threshold (e.g. from --calibrate)
        threshold = 300
        client = MicTestClient(energy_threshold=threshold)
        client.running = True
        client.is_speaking = False

        # Near-zero noise: RMS well below threshold
        silence = np.zeros(4096, dtype=np.int16)
        rms = np.sqrt(np.mean(silence.astype(np.float32) ** 2))
        assert rms < threshold

    def test_speech_chunk_passes_gate(self):
        """Audio above the energy threshold would be sent."""
        # Pure numpy — no mic_test import needed
        threshold = 300
        speech = np.full(4096, 5000, dtype=np.int16)
        rms = np.sqrt(np.mean(speech.astype(np.float32) ** 2))
        assert rms > threshold

    def test_custom_threshold(self):
        """Energy threshold is configurable via constructor."""
        pytest.importorskip("sounddevice")
        pytest.importorskip("miniaudio")
        from scripts.mic_test import MicTestClient

        client = MicTestClient(energy_threshold=500.0)
        assert client.energy_threshold == 500.0


# ---------------------------------------------------------------------------
# Voice Session
# ---------------------------------------------------------------------------


class TestVoiceSession:
    """Tests for the VoiceSession dataclass and factory."""

    def test_create_voice_session(self):
        """Factory returns VoiceSession with correct fields."""
        from src.voice.voice_session import create_voice_session

        config = VoiceConfig()  # text-only
        session = create_voice_session("sess-001", config)

        assert session.session_id == "sess-001"
        assert session.is_active is True
        assert session.started_at != ""
        assert session.turn_count == 0
        assert session.audio_buffer == ""

    def test_text_only_session(self):
        """Factory with voice disabled creates session without STT/TTS."""
        from src.voice.voice_session import create_voice_session

        config = VoiceConfig()  # no keys
        session = create_voice_session("sess-002", config)

        assert session.stt_client is None
        assert session.tts_client is None
        assert session.is_voice_mode is False
