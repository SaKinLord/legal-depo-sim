"""Audio utility functions — format conversion, silence detection, normalization.

Pure utility functions with no external API calls. Uses the built-in
wave module and numpy for audio processing.
"""

from __future__ import annotations

import io
import struct
import wave

import numpy as np


def pcm_to_wav(
    pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1
) -> bytes:
    """Convert raw PCM audio bytes to WAV format.

    Args:
        pcm_bytes: Raw 16-bit signed PCM audio data.
        sample_rate: Sample rate in Hz.
        channels: Number of audio channels.

    Returns:
        WAV-formatted audio bytes with proper header.
    """
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def detect_silence(audio_chunk: bytes, threshold_db: float = -40.0) -> bool:
    """Check if an audio chunk is silence.

    Args:
        audio_chunk: Raw 16-bit signed PCM audio data.
        threshold_db: dB threshold below which audio is considered silent.

    Returns:
        True if the audio chunk is below the silence threshold.
    """
    if len(audio_chunk) < 2:
        return True

    samples = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float64)
    if len(samples) == 0:
        return True

    rms = np.sqrt(np.mean(samples ** 2))
    if rms == 0:
        return True

    db = 20 * np.log10(rms / 32768.0)
    return db < threshold_db


def get_audio_duration(
    audio_bytes: bytes, sample_rate: int = 16000, sample_width: int = 2
) -> float:
    """Calculate the duration of audio in seconds.

    Attempts to read as WAV first; falls back to raw PCM calculation.

    Args:
        audio_bytes: Audio data (WAV or raw PCM).
        sample_rate: Sample rate in Hz (used for raw PCM fallback).
        sample_width: Bytes per sample (used for raw PCM fallback).

    Returns:
        Duration in seconds.
    """
    try:
        buf = io.BytesIO(audio_bytes)
        with wave.open(buf, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / rate
    except (wave.Error, EOFError, struct.error):
        # Raw PCM: duration = num_bytes / (sample_rate * sample_width)
        return len(audio_bytes) / (sample_rate * sample_width)


def normalize_audio(
    audio_bytes: bytes, target_db: float = -20.0
) -> bytes:
    """Normalize audio volume to a target dB level.

    Args:
        audio_bytes: Raw 16-bit signed PCM audio data.
        target_db: Target RMS level in dB (relative to full scale).

    Returns:
        Normalized 16-bit PCM audio bytes.
    """
    if len(audio_bytes) < 2:
        return audio_bytes

    samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float64)
    if len(samples) == 0:
        return audio_bytes

    rms = np.sqrt(np.mean(samples ** 2))
    if rms == 0:
        return audio_bytes

    current_db = 20 * np.log10(rms / 32768.0)
    gain_db = target_db - current_db
    gain_linear = 10 ** (gain_db / 20)

    normalized = samples * gain_linear
    normalized = np.clip(normalized, -32768, 32767)
    return normalized.astype(np.int16).tobytes()
