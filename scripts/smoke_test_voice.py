"""Smoke test for the voice pipeline — validates Deepgram STT + ElevenLabs TTS.

Tests each service independently, then attempts a round-trip if TTS is
available: text → TTS (ElevenLabs) → audio → STT (Deepgram) → text.

Usage::

    python -m scripts.smoke_test_voice
"""

from __future__ import annotations

import asyncio
import io
import math
import struct
import sys
import time

import structlog
from dotenv import load_dotenv

load_dotenv()

from src.voice.config import load_voice_config  # noqa: E402
from src.voice.stt_client import DeepgramSTTClient  # noqa: E402
from src.voice.tts_client import ElevenLabsTTSClient  # noqa: E402

logger = structlog.get_logger()


def _generate_test_wav(duration_s: float = 1.0, freq_hz: int = 440) -> bytes:
    """Generate a short WAV file with a sine tone for STT testing.

    Args:
        duration_s: Duration in seconds.
        freq_hz: Tone frequency in Hz.

    Returns:
        WAV file bytes (16-bit mono PCM, 16 kHz).
    """
    sample_rate = 16000
    num_samples = int(sample_rate * duration_s)
    buf = io.BytesIO()
    data_size = num_samples * 2
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + data_size))
    buf.write(b"WAVEfmt ")
    buf.write(
        struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
    )
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    for i in range(num_samples):
        sample = int(16000 * math.sin(2 * math.pi * freq_hz * i / sample_rate))
        buf.write(struct.pack("<h", sample))
    return buf.getvalue()


async def test_config_summary(config) -> None:
    """Print the resolved voice configuration."""
    print("--- Voice Config ---")
    print(f"  stt_enabled:        {config.stt_enabled}")
    print(f"  tts_enabled:        {config.tts_enabled}")
    print(f"  voice_enabled:      {config.voice_enabled}")
    print(f"  stt_model:          {config.stt_model}")
    print(f"  tts_model:          {config.tts_model}")
    print(f"  witness_voice:      {config.tts_witness_voice_id}")
    print(f"  counsel_voice:      {config.tts_counsel_voice_id}")
    print(f"  mentor_voice:       {config.tts_mentor_voice_id}")
    print(f"  silence_threshold:  {config.silence_threshold_ms}ms")
    assert config.stt_enabled, "STT not enabled — check DEEPGRAM_API_KEY"
    assert config.tts_enabled, "TTS not enabled — check ELEVENLABS_API_KEY"


async def test_stt_batch(config) -> None:
    """Test Deepgram STT — batch transcription with a test WAV."""
    print("\n--- STT Batch Test ---")
    stt = DeepgramSTTClient(config)

    wav = _generate_test_wav(duration_s=1.0)
    start = time.perf_counter()
    transcript = await stt.transcribe_audio(wav)
    elapsed_ms = (time.perf_counter() - start) * 1000

    print(f"  Audio:      {len(wav):,} bytes (1s silence/tone)")
    print(f"  Transcript: {transcript!r}")
    print(f"  Latency:    {elapsed_ms:.0f}ms")
    # Tone produces empty transcript — that's correct
    print("  Result:     PASS (auth + connection verified)")


async def test_tts_synthesis(config) -> bytes | None:
    """Test ElevenLabs TTS — synthesize a short phrase.

    Returns audio bytes on success, None if the account requires
    web sign-in (common for new accounts).
    """
    print("\n--- TTS Synthesis Test ---")
    tts = ElevenLabsTTSClient(config)

    text = "Objection, Your Honor. Leading question, Rule 611(c)."
    start = time.perf_counter()
    try:
        audio = await tts.synthesize(text)
    except PermissionError as exc:
        print(f"  SKIP: {exc}")
        print("  Action: Sign in at https://elevenlabs.io/ to activate TTS.")
        return None
    elapsed_ms = (time.perf_counter() - start) * 1000

    print(f"  Text:       {text!r}")
    print(f"  Audio size: {len(audio):,} bytes")
    print(f"  Latency:    {elapsed_ms:.0f}ms")
    print(f"  Voice ID:   {tts._voice_id}")
    assert len(audio) > 0, "TTS returned empty audio"
    print("  Result:     PASS")
    return audio


async def test_tts_voice_switching(config) -> None:
    """Test switching between witness, counsel, and mentor voices."""
    print("\n--- TTS Voice Switching ---")
    tts = ElevenLabsTTSClient(config)

    roles = {
        "witness": (
            config.tts_witness_voice_id,
            "I don't recall the specifics of that matter.",
        ),
        "counsel": (
            config.tts_counsel_voice_id,
            "Objection! Hearsay, Rule 802.",
        ),
        "mentor": (
            config.tts_mentor_voice_id,
            "Good follow-up. Pin down the timeline next.",
        ),
    }

    for role, (voice_id, text) in roles.items():
        tts.set_voice(voice_id)
        start = time.perf_counter()
        try:
            audio = await tts.synthesize(text)
        except PermissionError:
            print(f"  {role:<10} SKIP (sign-in required)")
            continue
        elapsed_ms = (time.perf_counter() - start) * 1000
        print(
            f"  {role:<10} voice={voice_id[:8]}... "
            f"{len(audio):>6,}B  {elapsed_ms:.0f}ms"
        )
        assert len(audio) > 0, f"Empty audio for {role}"

    print("  Result:     PASS")


async def test_stt_roundtrip(config, audio_bytes: bytes) -> None:
    """Test STT round-trip — transcribe TTS-generated audio."""
    print("\n--- STT Round-Trip Test ---")
    stt = DeepgramSTTClient(config)

    start = time.perf_counter()
    transcript = await stt.transcribe_audio(audio_bytes)
    elapsed_ms = (time.perf_counter() - start) * 1000

    print(f"  Audio size: {len(audio_bytes):,} bytes")
    print(f"  Transcript: {transcript!r}")
    print(f"  Latency:    {elapsed_ms:.0f}ms")
    assert len(transcript) > 0, "STT returned empty transcript"
    assert "objection" in transcript.lower(), (
        f"Expected 'objection' in transcript: {transcript!r}"
    )
    print("  Result:     PASS")


async def main() -> None:
    """Run all voice smoke tests."""
    config = load_voice_config()
    passed = 0
    skipped = 0

    await test_config_summary(config)
    passed += 1

    await test_stt_batch(config)
    passed += 1

    audio = await test_tts_synthesis(config)
    if audio is not None:
        passed += 1
        await test_stt_roundtrip(config, audio)
        passed += 1
        await test_tts_voice_switching(config)
        passed += 1
    else:
        skipped += 3
        print("\n  (Skipping round-trip and voice switching — TTS unavailable)")

    print(f"\n=== Voice smoke tests: {passed} passed, {skipped} skipped ===")
    if skipped:
        print("  TTS requires signing in at https://elevenlabs.io/")
        print("  After sign-in, re-run: python -m scripts.smoke_test_voice")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print(f"\nFAILED: {exc}", file=sys.stderr)
        sys.exit(1)
