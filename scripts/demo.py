"""End-to-end demo of the Legal Deposition Simulator.

Runs a 5-turn deposition session against the hostile_cfo persona using
the live API (requires llama-server running on port 8000 and the FastAPI
server on port 8080).

Usage:
    1. Start llama-server: bash serving/start_server.sh
    2. Start API:          uvicorn src.api.main:app --port 8080
    3. Run demo:           python scripts/demo.py

The script prints formatted output for each turn: user question,
objection (if any), witness response, and timing. Ends with mentor
feedback and scores.
"""

from __future__ import annotations

import sys
import time

import httpx

API_BASE = "http://localhost:8080"

# Pre-defined questions for the demo session
DEMO_QUESTIONS: list[dict[str, str]] = [
    {
        "label": "Setup — establish identity",
        "text": "State your name and title for the record.",
    },
    {
        "label": "Document-grounded — probe knowledge",
        "text": "When did you first learn about the quality control issues in Q3?",
    },
    {
        "label": "Leading question — should trigger objection",
        "text": "Isn't it true that you personally approved the shipment despite knowing about the defects?",
    },
    {
        "label": "Hearsay — should trigger objection",
        "text": "What did your colleague tell you about the defects in the manufacturing line?",
    },
    {
        "label": "Consistency test — probes for contradiction",
        "text": "Can you explain the discrepancy between your earlier statement and the audit report from September?",
    },
]


def _check_health(client: httpx.Client) -> None:
    """Verify that the API and LLM server are reachable."""
    try:
        resp = client.get(f"{API_BASE}/health", timeout=5)
        resp.raise_for_status()
        data = resp.json()
        print(f"  API status:  {data['status']}")
        print(f"  Model:       {data['model']}")
        print(f"  LLM URL:     {data['llm_base_url']}")
    except httpx.ConnectError:
        print(
            "\n[ERROR] Cannot connect to the API server at "
            f"{API_BASE}.\n"
            "Make sure the FastAPI server is running:\n"
            "  uvicorn src.api.main:app --port 8080\n"
        )
        sys.exit(1)
    except httpx.HTTPStatusError as exc:
        print(f"\n[ERROR] Health check failed: {exc.response.status_code}")
        sys.exit(1)


def _start_session(client: httpx.Client) -> str:
    """Start a new deposition session with the hostile_cfo persona."""
    resp = client.post(
        f"{API_BASE}/session/start",
        json={
            "persona_id": "hostile_cfo",
            "difficulty": "junior",
            "max_turns": len(DEMO_QUESTIONS),
        },
        timeout=30,
    )
    if resp.status_code == 409:
        print("\n[ERROR] A session is already active. Restart the API server.\n")
        sys.exit(1)
    resp.raise_for_status()
    data = resp.json()
    return data["session_id"]


def _run_turn(
    client: httpx.Client, session_id: str, question: str,
) -> dict:
    """Submit one question and return the turn result."""
    resp = client.post(
        f"{API_BASE}/session/{session_id}/turn",
        json={"user_text": question},
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def _print_turn(
    turn_num: int, label: str, question: str, result: dict, elapsed: float,
) -> None:
    """Print a formatted turn result."""
    print(f"\n{'='*70}")
    print(f"  Turn {turn_num}: {label}")
    print(f"{'='*70}")
    print(f"\n  [YOU]     {question}")

    objection = result.get("objection")
    if objection:
        obj_type = objection.get("type", "")
        obj_rule = objection.get("rule", "")
        obj_conf = objection.get("confidence", 0)
        obj_text = objection.get("text", "")
        print(f"\n  [COUNSEL] {obj_text}")
        print(f"            type={obj_type}  rule={obj_rule}  confidence={obj_conf:.2f}")

    witness = result.get("witness_response", "")
    if witness:
        print(f"\n  [WITNESS] {witness}")

    status = result.get("session_status", "active")
    turn = result.get("turn_count", 0)
    print(f"\n  status={status}  turn={turn}  elapsed={elapsed:.1f}s")


def _print_feedback(result: dict) -> None:
    """Print mentor feedback and scores from the final turn."""
    scores = result.get("scores")
    feedback = result.get("mentor_feedback")

    if not scores and not feedback:
        return

    print(f"\n{'='*70}")
    print("  MENTOR FEEDBACK")
    print(f"{'='*70}")

    if scores:
        print("\n  Scores:")
        for dim, val in scores.items():
            print(f"    {dim:.<30s} {val:.1f} / 10")

    if feedback:
        strengths = feedback.get("strengths", [])
        if strengths:
            print("\n  Strengths:")
            for s in strengths:
                print(f"    + {s}")

        improvements = feedback.get("improvements", [])
        if improvements:
            print("\n  Areas for improvement:")
            for i in improvements:
                print(f"    - {i}")

        notes = feedback.get("consistency_notes", [])
        if notes:
            print("\n  Consistency notes:")
            for n in notes:
                print(f"    * {n}")


def main() -> None:
    """Run the full demo session."""
    print("\n" + "="*70)
    print("  LEGAL MOCK DEPOSITION SIMULATOR — Live Demo")
    print("="*70)

    with httpx.Client(timeout=120.0) as client:
        # Health check
        print("\nChecking API health...")
        _check_health(client)

        # Start session
        print("\nStarting session (hostile_cfo persona)...")
        session_start = time.perf_counter()
        session_id = _start_session(client)
        print(f"  Session: {session_id}")
        print(f"  Setup time: {time.perf_counter() - session_start:.1f}s")

        # Run turns
        last_result: dict = {}
        for i, q in enumerate(DEMO_QUESTIONS, 1):
            turn_start = time.perf_counter()
            result = _run_turn(client, session_id, q["text"])
            elapsed = time.perf_counter() - turn_start
            _print_turn(i, q["label"], q["text"], result, elapsed)
            last_result = result

            # If session completed early (e.g., error), stop
            if result.get("session_status") in ("complete", "error"):
                break

        # Print mentor feedback (from last turn if session auto-completed)
        _print_feedback(last_result)

        # If session is still active, end it explicitly
        if last_result.get("session_status") == "active":
            print("\nEnding session...")
            resp = client.post(
                f"{API_BASE}/session/{session_id}/end",
                timeout=60,
            )
            if resp.status_code == 200:
                _print_feedback(resp.json())

    total = time.perf_counter() - session_start
    print(f"\n{'='*70}")
    print(f"  Demo complete. Total time: {total:.1f}s")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
