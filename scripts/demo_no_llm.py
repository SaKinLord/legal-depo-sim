"""Mock demo of the Legal Deposition Simulator — no GPU required.

Demonstrates the full pipeline architecture with mocked LLM responses.
Shows each processing stage: guardrails, RAG retrieval, objection
classification, witness generation, consistency checking, and mentor
feedback.

Usage:
    pip install -e ".[dev]"
    python scripts/demo_no_llm.py

No llama-server, GPU, or API keys needed. Clone, install, run.
"""

from __future__ import annotations

import time

# ── Mock data ────────────────────────────────────────────────────────────

MOCK_PERSONA = {
    "id": "hostile_cfo",
    "name": "Robert Harrington",
    "role": "Chief Financial Officer at Meridian Technologies Inc.",
    "traits": ["defensive", "short answers", "deflects blame", "corporate jargon"],
}

MOCK_RAG_CHUNKS = [
    {
        "exhibit_id": "EX-A",
        "source_doc": "q3_audit_report.pdf",
        "text": "The Q3 internal audit identified three material discrepancies in revenue recognition totaling $2.1M.",
        "relevance_score": 0.89,
    },
    {
        "exhibit_id": "EX-B",
        "source_doc": "email_chain_auditors.pdf",
        "text": "Email from R. Harrington to external auditor (Sept 14): 'Let's discuss the Q3 figures offline before the board meeting.'",
        "relevance_score": 0.82,
    },
]

MOCK_WITNESS_RESPONSES = [
    "Robert Harrington, Chief Financial Officer at Meridian Technologies. I've held this position for six years.",
    "I became aware of certain quality control discussions in late September. The specifics would have come through the normal reporting channels.",
    "",  # Objection sustained — no witness response
    "",  # Objection sustained — no witness response
    "I'd need to review the specific documents you're referencing. My earlier statement was based on the information available to me at the time.",
]

MOCK_OBJECTION_RESULTS = [
    None,  # No objection
    None,  # No objection
    {  # Leading question
        "type": "leading",
        "rule": "611(c)",
        "confidence": 0.87,
        "text": "Objection, Your Honor. That's a leading question. Rule 611(c) — counsel is suggesting the answer.",
    },
    {  # Hearsay
        "type": "hearsay",
        "rule": "802",
        "confidence": 0.91,
        "text": "Objection. Hearsay, Rule 802. Counsel is asking the witness to testify about out-of-court statements.",
    },
    None,  # No objection
]

MOCK_CONSISTENCY_FLAGS = [
    None, None, None, None,
    {
        "new_statement": "I'd need to review the specific documents...",
        "contradicted_statement": "I became aware of certain quality control discussions in late September.",
        "score": 0.76,
        "turn": 5,
    },
]

MOCK_MENTOR_FEEDBACK = {
    "scores": {
        "question_clarity": 7,
        "evidence_extraction": 6,
        "objection_handling": 5,
        "witness_control": 6,
        "overall": 6,
    },
    "strengths": [
        "Good opening — established witness identity clearly",
        "Question 2 effectively probed timeline of awareness",
    ],
    "improvements": [
        "Avoid leading questions (turn 3) — rephrase as open-ended",
        "Anticipate hearsay issues — ask what the witness directly observed instead",
        "When a contradiction is detected, follow up immediately to lock in the inconsistency",
    ],
    "consistency_notes": [
        "Turn 5: possible contradiction with turn 2 (similarity=0.76) — witness shifted from 'late September' awareness to claiming insufficient information",
    ],
}

DEMO_QUESTIONS = [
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


# ── Pipeline simulation ──────────────────────────────────────────────────

def _simulate_pii_scrub(text: str) -> tuple[str, list[str]]:
    """Simulate PII scrubbing (regex-based, <1ms)."""
    import re
    pii_found: list[str] = []
    # Check for email pattern
    if re.search(r"\b[\w.]+@[\w.]+\.\w+\b", text):
        pii_found.append("EMAIL")
    # Check for SSN pattern
    if re.search(r"\b\d{3}-\d{2}-\d{4}\b", text):
        pii_found.append("SSN")
    return text, pii_found


def _simulate_content_filter(text: str) -> tuple[bool, str | None]:
    """Simulate content filter check (<1ms)."""
    import re
    advice_pattern = re.compile(r"\bshould\s+I\s+(?:sue|file|settle)\b", re.IGNORECASE)
    if advice_pattern.search(text):
        return False, "Legal advice request detected"
    return True, None


def _print_header() -> None:
    """Print demo header."""
    print("\n" + "=" * 70)
    print("  LEGAL MOCK DEPOSITION SIMULATOR — Architecture Demo (No GPU)")
    print("=" * 70)
    print()
    print("  This demo shows the full processing pipeline with mocked LLM")
    print("  responses. No llama-server or GPU required.")
    print()
    print(f"  Persona: {MOCK_PERSONA['name']} ({MOCK_PERSONA['role']})")
    print(f"  Traits:  {', '.join(MOCK_PERSONA['traits'])}")
    print()


def _print_stage(name: str, detail: str = "", elapsed_ms: float = 0) -> None:
    """Print a pipeline stage with timing."""
    elapsed_str = f"  ({elapsed_ms:.1f}ms)" if elapsed_ms else ""
    if detail:
        print(f"    [{name}]{elapsed_str} {detail}")
    else:
        print(f"    [{name}]{elapsed_str}")


def _run_turn(turn_num: int, question: dict) -> None:
    """Simulate one complete turn through the pipeline."""
    idx = turn_num - 1
    print(f"\n{'='*70}")
    print(f"  Turn {turn_num}: {question['label']}")
    print(f"{'='*70}")
    print(f"\n  [YOU] {question['text']}")
    print()

    # Stage 1: Guardrails — PII scrubbing
    t0 = time.perf_counter()
    _, pii = _simulate_pii_scrub(question["text"])
    pii_ms = (time.perf_counter() - t0) * 1000
    pii_detail = f"PII found: {pii}" if pii else "clean"
    _print_stage("PII Scrubber", pii_detail, pii_ms)

    # Stage 2: Guardrails — Content filter
    t0 = time.perf_counter()
    is_safe, reason = _simulate_content_filter(question["text"])
    cf_ms = (time.perf_counter() - t0) * 1000
    cf_detail = "safe" if is_safe else f"BLOCKED: {reason}"
    _print_stage("Content Filter", cf_detail, cf_ms)

    if not is_safe:
        print(f"\n  [SYSTEM] Input blocked: {reason}")
        return

    # Stage 3: RAG retrieval
    t0 = time.perf_counter()
    time.sleep(0.001)  # Simulate embedding + search
    rag_ms = (time.perf_counter() - t0) * 1000
    _print_stage(
        "RAG Retrieval",
        f"top-2 chunks from Weaviate (MiniLM-L6-v2, 384-dim)",
        rag_ms,
    )
    for chunk in MOCK_RAG_CHUNKS:
        print(f"      [{chunk['exhibit_id']}] {chunk['source_doc']} "
              f"(score={chunk['relevance_score']:.2f})")
        print(f"        \"{chunk['text'][:80]}...\"")

    # Stage 4: Objection check (DeBERTa classifier)
    t0 = time.perf_counter()
    objection = MOCK_OBJECTION_RESULTS[idx]
    time.sleep(0.001)  # Simulate DeBERTa inference
    obj_ms = (time.perf_counter() - t0) * 1000
    if objection:
        _print_stage(
            "DeBERTa Classifier",
            f"OBJECTION: {objection['type']} (confidence={objection['confidence']:.2f})",
            obj_ms,
        )
        print(f"\n  [COUNSEL] {objection['text']}")
        print(f"            rule={objection['rule']}  ruling=sustained")

        # When sustained, no witness response
        if not MOCK_WITNESS_RESPONSES[idx]:
            print(f"\n  [SYSTEM] Question sustained — witness does not answer.")
            return
    else:
        _print_stage("DeBERTa Classifier", "no objection", obj_ms)

    # Stage 5: Witness LLM response
    witness_text = MOCK_WITNESS_RESPONSES[idx]
    if witness_text:
        t0 = time.perf_counter()
        time.sleep(0.005)  # Simulate LLM generation
        llm_ms = (time.perf_counter() - t0) * 1000
        _print_stage(
            "Witness LLM",
            f"Qwen 3.5-0.8B (temp=0.7, max_tokens=200)",
            llm_ms,
        )
        print(f"\n  [WITNESS] {witness_text}")

    # Stage 6: PII scrub on output
    t0 = time.perf_counter()
    _, out_pii = _simulate_pii_scrub(witness_text)
    out_pii_ms = (time.perf_counter() - t0) * 1000
    _print_stage("Output PII Scrub", "clean" if not out_pii else f"redacted: {out_pii}", out_pii_ms)

    # Stage 7: Consistency check
    flag = MOCK_CONSISTENCY_FLAGS[idx]
    t0 = time.perf_counter()
    time.sleep(0.001)  # Simulate embedding comparison
    cons_ms = (time.perf_counter() - t0) * 1000
    if flag:
        _print_stage(
            "Consistency Checker",
            f"CONTRADICTION detected (similarity={flag['score']:.2f})",
            cons_ms,
        )
        print(f"      vs turn {flag['turn']}: \"{flag['contradicted_statement'][:60]}...\"")
    else:
        _print_stage("Consistency Checker", "consistent", cons_ms)


def _print_mentor_feedback() -> None:
    """Print the mock mentor feedback."""
    fb = MOCK_MENTOR_FEEDBACK
    print(f"\n{'='*70}")
    print("  MENTOR FEEDBACK (DepositionMentor, temp=0.3, max_tokens=512)")
    print(f"{'='*70}")

    print("\n  Scores:")
    for dim, val in fb["scores"].items():
        bar = "#" * val + "." * (10 - val)
        print(f"    {dim:.<30s} [{bar}] {val}/10")

    print("\n  Strengths:")
    for s in fb["strengths"]:
        print(f"    + {s}")

    print("\n  Areas for improvement:")
    for i in fb["improvements"]:
        print(f"    - {i}")

    if fb["consistency_notes"]:
        print("\n  Consistency notes:")
        for n in fb["consistency_notes"]:
            print(f"    * {n}")


def main() -> None:
    """Run the mock demo."""
    _print_header()

    total_start = time.perf_counter()

    for i, q in enumerate(DEMO_QUESTIONS, 1):
        _run_turn(i, q)

    _print_mentor_feedback()

    total = time.perf_counter() - total_start
    print(f"\n{'='*70}")
    print(f"  Demo complete. Total time: {total:.2f}s")
    print()
    print("  This was a mock demo showing the pipeline architecture.")
    print("  For a live demo with real LLM responses, run:")
    print("    1. Start llama-server (see README.md)")
    print("    2. uvicorn src.api.main:app --port 8080")
    print("    3. python scripts/demo.py")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
