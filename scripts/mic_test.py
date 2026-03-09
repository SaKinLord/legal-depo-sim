"""Live microphone test for the deposition voice pipeline.

Captures mic audio, streams it to the FastAPI WebSocket endpoint,
and plays back witness/counsel responses through speakers. Shows
a terminal UI with STT transcription, objections, and witness text.

Requirements:
    pip install sounddevice miniaudio numpy websockets httpx

Services required (all must be running):
    - llama-server on :8000
    - Weaviate on :8090
    - FastAPI on :8080  (uvicorn src.api.main:app --port 8080)

Usage:
    python scripts/mic_test.py                           # mic + speakers
    python scripts/mic_test.py --text                    # keyboard input
    python scripts/mic_test.py --persona evasive_executive
    python scripts/mic_test.py --calibrate               # find noise floor
    python scripts/mic_test.py --energy-threshold 350    # custom gate
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
import time

import httpx
import miniaudio
import numpy as np
import sounddevice as sd
import websockets

# ---------------------------------------------------------------------------
# Audio config (matches Deepgram Nova-2 expectations)
# ---------------------------------------------------------------------------
MIC_RATE = 16_000  # 16 kHz
MIC_CHANNELS = 1  # mono
MIC_DTYPE = "int16"  # 16-bit signed PCM
MIC_BLOCKSIZE = 4096  # ~256 ms per chunk at 16 kHz
MIC_ENERGY_THRESHOLD = (
    0  # RMS amplitude floor — 0 disables gate; use --calibrate to find your noise floor
)
KEEPALIVE_INTERVAL = 7.0  # seconds between Deepgram keepalive messages during silence
CALIBRATION_SECONDS = 3  # how long --calibrate records ambient noise
PREFERRED_MIC = "Mikrofon (High Definition Audio"  # preferred input device name

PLAY_RATE = 44_100  # TTS output is MP3 44.1 kHz

# ---------------------------------------------------------------------------
# Server endpoints
# ---------------------------------------------------------------------------
API_BASE = "http://localhost:8080"
WS_BASE = "ws://localhost:8080"

# ---------------------------------------------------------------------------
# ANSI terminal formatting
# ---------------------------------------------------------------------------
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
MAGENTA = "\033[95m"
CYAN = "\033[96m"


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------


def _print_banner() -> None:
    print(f"\n{BOLD}Legal Deposition Simulator — Live Mic Test{RESET}")
    print(f"{DIM}{'=' * 50}{RESET}\n")


def _print_status(state: str) -> None:
    icons = {
        "listening": f"{GREEN}[*] Listening{RESET}",
        "processing": f"{YELLOW}[~] Processing...{RESET}",
        "speaking": f"{CYAN}[>] Speaking{RESET}",
        "complete": f"{MAGENTA}[x] Session complete{RESET}",
    }
    print(f"  {icons.get(state, state)}")


def _print_transcript(role: str, text: str) -> None:
    colors = {"user": BLUE, "witness": GREEN, "counsel": RED, "mentor": MAGENTA}
    c = colors.get(role, RESET)
    label = "You (STT)" if role == "user" else role.capitalize()
    print(f"  {c}{label}: {text}{RESET}")


def _print_objection(msg: dict) -> None:
    obj_type = msg.get("objection_type", "unknown")
    rule = msg.get("rule", "")
    text = msg.get("text", "")
    ruling = msg.get("ruling", "")
    print(f"\n  {RED}{BOLD}!! OBJECTION ({obj_type}) — Rule {rule}{RESET}")
    print(f"  {RED}{text}{RESET}")
    print(f"  {YELLOW}Ruling: {ruling}{RESET}\n")


def _print_mentor(msg: dict) -> None:
    feedback = msg.get("feedback", {})
    scores = feedback.get("scores") or {}
    details = feedback.get("details") or {}
    print(f"\n  {MAGENTA}{BOLD}-- Mentor Feedback --{RESET}")
    for k, v in scores.items():
        print(f"  {MAGENTA}  {k}: {v}{RESET}")
    if details:
        for k, v in details.items():
            print(f"  {MAGENTA}  {k}: {v}{RESET}")
    print()


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------


def _find_preferred_mic() -> int | None:
    """Find the first input device whose name contains PREFERRED_MIC.

    Returns:
        Device index if found, None to fall back to system default.
    """
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0 and PREFERRED_MIC in d["name"]:
            return i
    return None


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def _run_calibration(device: int | None) -> None:
    """Record ambient noise and suggest an energy threshold.

    Captures mic audio for CALIBRATION_SECONDS, prints the RMS of each
    chunk, then recommends a threshold at 2x the max silence RMS.

    Args:
        device: Audio input device index, or None for default.
    """
    rms_values: list[float] = []

    mic_name = sd.query_devices(device if device is not None else sd.default.device[0])[
        "name"
    ]
    print(f"\n{BOLD}Energy Gate Calibration{RESET}")
    print(f"{DIM}{'=' * 50}{RESET}")
    print(f"  {CYAN}Mic: {mic_name}{RESET}")
    print(f"  {YELLOW}Stay silent for {CALIBRATION_SECONDS} seconds...{RESET}\n")

    def _callback(
        indata: np.ndarray,
        frames: int,
        time_info: dict,
        status: sd.CallbackFlags,
    ) -> None:
        rms = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2)))
        rms_values.append(rms)
        bar_len = min(int(rms / 50), 40)
        bar = "#" * bar_len
        print(f"  RMS: {rms:7.1f}  {DIM}{bar}{RESET}")

    with sd.InputStream(
        samplerate=MIC_RATE,
        channels=MIC_CHANNELS,
        dtype=MIC_DTYPE,
        blocksize=MIC_BLOCKSIZE,
        device=device,
        callback=_callback,
    ):
        time.sleep(CALIBRATION_SECONDS)

    if not rms_values:
        print(f"\n  {RED}No audio captured.{RESET}")
        return

    avg_rms = sum(rms_values) / len(rms_values)
    max_rms = max(rms_values)
    suggested = int(max_rms * 2)

    print(f"\n  {BOLD}Results ({len(rms_values)} chunks):{RESET}")
    print(f"  {DIM}  Avg RMS: {avg_rms:.1f}{RESET}")
    print(f"  {DIM}  Max RMS: {max_rms:.1f}{RESET}")
    print(f"  {GREEN}{BOLD}  Suggested threshold: {suggested}{RESET}")
    print(
        f"\n  {DIM}Usage: python scripts/mic_test.py "
        f"--energy-threshold {suggested}{RESET}"
    )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class MicTestClient:
    """WebSocket client for live mic testing of the voice pipeline."""

    def __init__(
        self,
        persona_id: str = "hostile_cfo",
        text_mode: bool = False,
        device: int | None = None,
        energy_threshold: float = MIC_ENERGY_THRESHOLD,
    ) -> None:
        self.persona_id = persona_id
        self.text_mode = text_mode
        self.device = device
        self.energy_threshold = energy_threshold
        self.running = False
        self.is_speaking = False
        self._ws: websockets.ClientConnection | None = None
        self._audio_buffer = bytearray()
        self._last_audio_sent: float = 0.0

    async def run(self) -> None:
        """Create session, connect WebSocket, stream audio, play responses."""
        self.running = True
        _print_banner()

        # Verify FastAPI is reachable
        await self._check_services()

        # Create deposition session via REST
        print(f"  {CYAN}Creating session (persona={self.persona_id})...{RESET}")
        session_id, greeting = await self._create_session()
        print(f"  {GREEN}Session: {session_id}{RESET}")
        print(f"  {GREEN}Witness: {greeting}{RESET}\n")

        # Connect WebSocket
        ws_url = f"{WS_BASE}/session/{session_id}/voice"
        print(f"  {CYAN}Connecting to {ws_url}...{RESET}")

        try:
            async with websockets.connect(ws_url) as ws:
                self._ws = ws
                await ws.send(json.dumps({"type": "control", "action": "start"}))

                if self.text_mode:
                    print(f"\n  {GREEN}Text mode — type your questions below{RESET}")
                    print(f"  {DIM}Type 'quit' or Ctrl+C to end{RESET}\n")
                    input_coro = self._stream_text()
                else:
                    mic_name = sd.query_devices(
                        self.device if self.device is not None else sd.default.device[0]
                    )["name"]
                    print(f"\n  {GREEN}Mic: {mic_name}{RESET}")
                    print(f"  {GREEN}Microphone active — speak your questions{RESET}")
                    print(f"  {DIM}Press Ctrl+C to end session{RESET}\n")
                    input_coro = self._stream_mic()

                input_task = asyncio.create_task(input_coro)
                recv_task = asyncio.create_task(self._receive_messages())

                done, pending = await asyncio.wait(
                    {input_task, recv_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for t in pending:
                    t.cancel()
                    try:
                        await t
                    except asyncio.CancelledError:
                        pass

        except websockets.exceptions.InvalidStatus as exc:
            print(f"  {RED}WebSocket rejected (HTTP {exc.response.status_code}){RESET}")
            print(f"  {DIM}Is the session still active?{RESET}")
        except (ConnectionRefusedError, OSError) as exc:
            print(f"  {RED}Cannot connect: {exc}{RESET}")
        finally:
            self.running = False

    # ------------------------------------------------------------------
    # Service checks
    # ------------------------------------------------------------------

    async def _check_services(self) -> None:
        """Verify FastAPI is reachable before proceeding."""
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{API_BASE}/health")
                resp.raise_for_status()
                data = resp.json()
                print(f"  {GREEN}API ok — model: {data.get('model', '?')}{RESET}")
        except httpx.ConnectError:
            print(f"  {RED}Cannot reach FastAPI at {API_BASE}{RESET}")
            print(f"  {DIM}Start: uvicorn src.api.main:app --port 8080{RESET}")
            sys.exit(1)
        except Exception as exc:
            print(f"  {RED}Health check failed: {exc}{RESET}")
            sys.exit(1)

    async def _create_session(self) -> tuple[str, str]:
        """POST /session/start -> (session_id, greeting)."""
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{API_BASE}/session/start",
                json={
                    "case_id": "default",
                    "persona_id": self.persona_id,
                    "difficulty": "junior",
                    "max_turns": 10,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data["session_id"], data["greeting"]

    # ------------------------------------------------------------------
    # Input: microphone
    # ------------------------------------------------------------------

    async def _stream_mic(self) -> None:
        """Capture mic audio via sounddevice and stream as base64 over WS.

        Includes an energy gate that filters chunks below the RMS
        threshold. When the gate is filtering (silence), sends a
        Deepgram keepalive message every KEEPALIVE_INTERVAL seconds
        to prevent the server-side STT connection from timing out.
        """
        loop = asyncio.get_running_loop()
        audio_queue: asyncio.Queue[bytes] = asyncio.Queue()

        def _mic_callback(
            indata: np.ndarray,
            frames: int,
            time_info: dict,
            status: sd.CallbackFlags,
        ) -> None:
            if status:
                print(f"  {YELLOW}Mic: {status}{RESET}")
            if not self.running or self.is_speaking:
                return
            # Energy gate: skip chunks below the silence floor to filter
            # background noise/static that would falsely trigger barge-in
            rms = np.sqrt(np.mean(indata.astype(np.float32) ** 2))
            if rms < self.energy_threshold:
                return
            loop.call_soon_threadsafe(audio_queue.put_nowait, indata.tobytes())

        self._last_audio_sent = time.monotonic()

        with sd.InputStream(
            samplerate=MIC_RATE,
            channels=MIC_CHANNELS,
            dtype=MIC_DTYPE,
            blocksize=MIC_BLOCKSIZE,
            device=self.device,
            callback=_mic_callback,
        ):
            while self.running:
                try:
                    data = await asyncio.wait_for(audio_queue.get(), timeout=0.5)
                    encoded = base64.b64encode(data).decode("ascii")
                    await self._ws.send(json.dumps({"type": "audio", "data": encoded}))
                    self._last_audio_sent = time.monotonic()
                except asyncio.TimeoutError:
                    # No audio passed the energy gate — send keepalive
                    # to prevent Deepgram from timing out
                    elapsed = time.monotonic() - self._last_audio_sent
                    if elapsed >= KEEPALIVE_INTERVAL:
                        await self._ws.send(json.dumps({"type": "keepalive"}))
                        self._last_audio_sent = time.monotonic()
                    continue
                except websockets.exceptions.ConnectionClosed:
                    break

    # ------------------------------------------------------------------
    # Input: keyboard (text fallback)
    # ------------------------------------------------------------------

    async def _stream_text(self) -> None:
        """Read keyboard input and send as text messages over WS."""
        while self.running:
            try:
                line = await asyncio.to_thread(input, f"  {BLUE}You > {RESET}")
                line = line.strip()
                if not line or line.lower() == "quit":
                    await self._ws.send(
                        json.dumps({"type": "control", "action": "end"})
                    )
                    break
                await self._ws.send(json.dumps({"type": "text", "text": line}))
            except EOFError:
                break
            except websockets.exceptions.ConnectionClosed:
                break

    # ------------------------------------------------------------------
    # Receive: handle server messages
    # ------------------------------------------------------------------

    async def _receive_messages(self) -> None:
        """Handle incoming WebSocket messages.

        Audio chunks are accumulated in a buffer and played when the
        next non-audio message arrives (indicating the TTS stream for
        that speaker is complete).
        """
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                msg_type = msg.get("type", "")

                if msg_type == "audio":
                    self._audio_buffer.extend(base64.b64decode(msg["data"]))
                    continue

                # Non-audio message: play any accumulated audio first
                if self._audio_buffer:
                    self.is_speaking = True
                    audio_data = bytes(self._audio_buffer)
                    self._audio_buffer.clear()
                    try:
                        await asyncio.to_thread(self._play_mp3, audio_data)
                    finally:
                        self.is_speaking = False

                # Dispatch by type
                if msg_type == "transcript":
                    _print_transcript(msg.get("role", ""), msg.get("text", ""))

                elif msg_type == "objection":
                    _print_objection(msg)

                elif msg_type == "status":
                    state = msg.get("state", "")
                    _print_status(state)
                    if state == "complete":
                        self.running = False
                        break

                elif msg_type == "mentor":
                    _print_mentor(msg)

                elif msg_type == "error":
                    print(f"  {RED}Error: {msg.get('detail', '')}{RESET}")

        except websockets.exceptions.ConnectionClosed:
            print(f"\n  {YELLOW}Connection closed by server{RESET}")

    # ------------------------------------------------------------------
    # Audio playback
    # ------------------------------------------------------------------

    def _play_mp3(self, mp3_bytes: bytes) -> None:
        """Decode MP3 bytes and play through speakers (blocking, runs in thread)."""
        try:
            decoded = miniaudio.decode(
                mp3_bytes,
                output_format=miniaudio.SampleFormat.SIGNED16,
                nchannels=1,
                sample_rate=PLAY_RATE,
            )
            audio = np.frombuffer(decoded.samples, dtype=np.int16)
            sd.play(audio, samplerate=PLAY_RATE, blocking=True)
        except Exception as exc:
            print(f"  {RED}Playback error: {exc}{RESET}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse args and run the mic test client."""
    parser = argparse.ArgumentParser(
        description="Live mic test for the deposition voice pipeline",
    )
    parser.add_argument(
        "--persona",
        default="hostile_cfo",
        choices=["hostile_cfo", "cooperative_engineer", "evasive_executive"],
        help="Witness persona (default: hostile_cfo)",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Use keyboard input instead of microphone",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        help="Audio input device index (run with --list-devices to see options)",
    )
    parser.add_argument(
        "--energy-threshold",
        type=float,
        default=MIC_ENERGY_THRESHOLD,
        help=f"RMS amplitude floor for silence gate (default: {MIC_ENERGY_THRESHOLD})",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Record ambient noise for 3s and suggest an energy threshold",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio input devices and exit",
    )
    args = parser.parse_args()

    if args.list_devices:
        devices = sd.query_devices()
        print(f"\n  {BOLD}Available input devices:{RESET}")
        for i, d in enumerate(devices):
            if d["max_input_channels"] > 0:
                marker = " <-- default" if i == sd.default.device[0] else ""
                print(
                    f"  [{i}] {d['name']} "
                    f"({int(d['default_samplerate'])} Hz, "
                    f"{d['max_input_channels']}ch){marker}"
                )
        print(f"\n  {DIM}Usage: python scripts/mic_test.py --device 2{RESET}")
        sys.exit(0)

    device = args.device
    if device is None:
        device = _find_preferred_mic()

    if args.calibrate:
        _run_calibration(device)
        sys.exit(0)

    client = MicTestClient(
        persona_id=args.persona,
        text_mode=args.text,
        device=device,
        energy_threshold=args.energy_threshold,
    )
    try:
        asyncio.run(client.run())
    except KeyboardInterrupt:
        print(f"\n  {YELLOW}Interrupted{RESET}")
    print(f"  {DIM}Session ended.{RESET}")


if __name__ == "__main__":
    main()
