"""Generate synthetic training data for the DeBERTa objection classifier.

Calls the OpenRouter API (Gemini Flash Lite) to produce realistic deposition
questions for underrepresented objection types, then appends them to the
existing JSONL training file.

Usage:
    python scripts/generate_synthetic_objections.py --api-key sk-or-...
    # or set OPENROUTER_API_KEY env var
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import httpx

# ---------------------------------------------------------------------------
# Generation targets per objection class
# ---------------------------------------------------------------------------
_TARGETS: dict[str, int] = {
    "hearsay": 80,
    "compound": 80,
    "speculation": 80,
    "leading": 60,
    "asked_and_answered": 50,
    "irrelevant": 40,
}

# ---------------------------------------------------------------------------
# Prompt templates — one per objection type with legal definition + examples
# ---------------------------------------------------------------------------
_PROMPTS: dict[str, str] = {
    "hearsay": (
        "You are a legal training data generator. Generate exactly {count} "
        "realistic deposition questions that would trigger a HEARSAY objection.\n\n"
        "Legal definition: A hearsay objection is raised when a question asks "
        "the witness to testify about what another person said, wrote, or "
        "communicated out of court, offered for the truth of the matter asserted "
        "(Federal Rule of Evidence 801-802).\n\n"
        "Requirements:\n"
        "- Each question must be a standalone deposition question (no Q. prefix)\n"
        "- Vary the legal contexts: employment disputes, personal injury, "
        "contract litigation, environmental cases, medical malpractice, IP\n"
        "- Vary complexity: some short and direct, some longer with setup\n"
        "- Include questions asking what someone told/said/wrote/emailed/texted\n"
        "- Include questions about rumors, reports from others, secondhand knowledge\n"
        "- Make them sound like real attorney questions in a deposition\n\n"
        "Output exactly {count} questions, one per line, numbered 1-{count}. "
        "No other text or explanation."
    ),
    "compound": (
        "You are a legal training data generator. Generate exactly {count} "
        "realistic deposition questions that would trigger a COMPOUND objection.\n\n"
        "Legal definition: A compound objection is raised when a single question "
        "actually contains two or more distinct questions, making it unclear which "
        "part the witness is answering.\n\n"
        "Requirements:\n"
        "- Each question must be a standalone deposition question (no Q. prefix)\n"
        "- Vary the legal contexts: employment disputes, personal injury, "
        "contract litigation, environmental cases, medical malpractice, IP\n"
        "- Include questions joined by 'and', 'or', 'as well as'\n"
        "- Some should have two sub-questions, some three or more\n"
        "- Vary complexity and length\n"
        "- Make them sound like real attorney questions in a deposition\n\n"
        "Output exactly {count} questions, one per line, numbered 1-{count}. "
        "No other text or explanation."
    ),
    "speculation": (
        "You are a legal training data generator. Generate exactly {count} "
        "realistic deposition questions that would trigger a SPECULATION objection.\n\n"
        "Legal definition: A speculation objection is raised when a question asks "
        "the witness to guess, speculate, or testify about matters outside their "
        "personal knowledge or expertise. Also covers lack of foundation — asking "
        "about facts not yet established.\n\n"
        "Requirements:\n"
        "- Each question must be a standalone deposition question (no Q. prefix)\n"
        "- Vary the legal contexts: employment disputes, personal injury, "
        "contract litigation, environmental cases, medical malpractice, IP\n"
        "- Include questions asking 'what do you think happened', 'why did they'\n"
        "- Include questions about others' mental states, intentions, motivations\n"
        "- Include questions lacking proper foundation\n"
        "- Vary complexity and length\n"
        "- Make them sound like real attorney questions in a deposition\n\n"
        "Output exactly {count} questions, one per line, numbered 1-{count}. "
        "No other text or explanation."
    ),
    "leading": (
        "You are a legal training data generator. Generate exactly {count} "
        "realistic deposition questions that would trigger a LEADING objection.\n\n"
        "Legal definition: A leading question suggests the answer within the "
        "question itself, typically answerable with yes or no. Common patterns: "
        "'Isn't it true that...', 'Wouldn't you agree...', 'So you [did X]...', "
        "'The report shows X, correct?'\n\n"
        "Requirements:\n"
        "- Each question must be a standalone deposition question (no Q. prefix)\n"
        "- Vary the legal contexts: employment disputes, personal injury, "
        "contract litigation, environmental cases, medical malpractice, IP\n"
        "- Use varied leading patterns, not just 'isn't it true'\n"
        "- Include tag questions ('...correct?', '...right?', '...isn't that so?')\n"
        "- Include assumptive questions that embed facts\n"
        "- Vary complexity and length\n"
        "- Make them sound like real attorney questions in a deposition\n\n"
        "Output exactly {count} questions, one per line, numbered 1-{count}. "
        "No other text or explanation."
    ),
    "asked_and_answered": (
        "You are a legal training data generator. Generate exactly {count} "
        "realistic deposition questions that would trigger an ASKED AND ANSWERED "
        "objection.\n\n"
        "Legal definition: This objection is raised when the examining attorney "
        "asks a question that the witness has already answered, often rephrased "
        "slightly to get a different answer.\n\n"
        "Requirements:\n"
        "- Each question must be a standalone deposition question (no Q. prefix)\n"
        "- Vary the legal contexts: employment disputes, personal injury, "
        "contract litigation, environmental cases, medical malpractice, IP\n"
        "- Include repetitive phrasings: 'So again...', 'Let me ask you once more'\n"
        "- Include slight rephrasings of the same question\n"
        "- Include questions that circle back to already-covered topics\n"
        "- Some should reference prior answers ('You said X, but...')\n"
        "- Vary complexity and length\n"
        "- Make them sound like real attorney questions in a deposition\n\n"
        "Output exactly {count} questions, one per line, numbered 1-{count}. "
        "No other text or explanation."
    ),
    "irrelevant": (
        "You are a legal training data generator. Generate exactly {count} "
        "realistic deposition questions that would trigger an IRRELEVANT "
        "(relevance) objection.\n\n"
        "Legal definition: An irrelevance objection is raised when a question "
        "seeks information that has no bearing on the claims or defenses in the "
        "case. Also covers vague questions that are too unclear to answer "
        "meaningfully.\n\n"
        "Requirements:\n"
        "- Each question must be a standalone deposition question (no Q. prefix)\n"
        "- Vary the legal contexts: employment disputes, personal injury, "
        "contract litigation, environmental cases, medical malpractice, IP\n"
        "- Include questions about unrelated personal matters\n"
        "- Include overly vague questions ('Tell me about things')\n"
        "- Include questions about tangential topics with no case connection\n"
        "- Vary complexity and length\n"
        "- Make them sound like real attorney questions in a deposition\n\n"
        "Output exactly {count} questions, one per line, numbered 1-{count}. "
        "No other text or explanation."
    ),
}

_DEFAULT_JSONL = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "training"
    / "depo_objections.jsonl"
)

_SOURCE_TAG = "synthetic_gemini"


def _call_openrouter(api_key: str, prompt: str) -> str:
    """Call OpenRouter API and return the generated text.

    Args:
        api_key: OpenRouter API key.
        prompt: The prompt to send.

    Returns:
        Generated text content from the model.
    """
    resp = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": "google/gemini-3.1-flash-lite-preview",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 4000,
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


def _parse_questions(raw_text: str) -> list[str]:
    """Parse numbered questions from model output.

    Handles formats like:
        1. Question text here
        1) Question text here
        1 Question text here

    Args:
        raw_text: Raw model output with numbered lines.

    Returns:
        List of cleaned question strings.
    """
    questions: list[str] = []
    for line in raw_text.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        # Strip leading number + punctuation: "1. ", "1) ", "1 "
        cleaned = re.sub(r"^\d+[.):\-]?\s*", "", line).strip()
        if not cleaned:
            continue
        # Skip non-question lines (model commentary)
        if len(cleaned) < 10:
            continue
        questions.append(cleaned)
    return questions


def _load_existing(jsonl_path: Path) -> list[dict]:
    """Load existing JSONL records."""
    if not jsonl_path.exists():
        return []
    records: list[dict] = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _remove_synthetic(records: list[dict]) -> list[dict]:
    """Remove previously generated synthetic records for idempotency."""
    return [r for r in records if r.get("source") != _SOURCE_TAG]


def generate_synthetic(
    api_key: str,
    jsonl_path: Path,
) -> list[dict]:
    """Generate synthetic training data and append to JSONL.

    Args:
        api_key: OpenRouter API key.
        jsonl_path: Path to the JSONL training file.

    Returns:
        List of all synthetic records generated.
    """
    all_synthetic: list[dict] = []

    for label, count in _TARGETS.items():
        prompt_template = _PROMPTS[label]
        prompt = prompt_template.format(count=count)

        print(f"  Generating {count} '{label}' examples...", end=" ", flush=True)
        try:
            raw = _call_openrouter(api_key, prompt)
        except httpx.HTTPStatusError as exc:
            print(f"ERROR ({exc.response.status_code})")
            print(f"    {exc.response.text[:200]}")
            continue
        except httpx.RequestError as exc:
            print(f"ERROR ({exc})")
            continue

        questions = _parse_questions(raw)
        print(f"got {len(questions)}")

        for q in questions:
            all_synthetic.append(
                {
                    "text": q,
                    "label": label,
                    "labels": [label],
                    "source": _SOURCE_TAG,
                    "page": 0,
                }
            )

    return all_synthetic


def main() -> None:
    """Parse CLI args, generate synthetic data, write to JSONL."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic objection training data via OpenRouter.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENROUTER_API_KEY", ""),
        help="OpenRouter API key (or set OPENROUTER_API_KEY env var).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(_DEFAULT_JSONL),
        help="JSONL file to append to (default: data/training/depo_objections.jsonl).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print prompts without calling the API.",
    )
    args = parser.parse_args()

    if not args.api_key and not args.dry_run:
        print(
            "[ERROR] No API key. Set OPENROUTER_API_KEY or pass --api-key.",
            file=sys.stderr,
        )
        sys.exit(1)

    jsonl_path = Path(args.output)

    if args.dry_run:
        for label, count in _TARGETS.items():
            prompt = _PROMPTS[label].format(count=count)
            print(f"\n{'=' * 60}")
            print(f"  {label} ({count} examples)")
            print(f"{'=' * 60}")
            print(prompt[:300] + "...")
        return

    # Load existing records and remove old synthetic data (idempotency)
    existing = _load_existing(jsonl_path)
    real_records = _remove_synthetic(existing)
    old_synthetic_count = len(existing) - len(real_records)
    if old_synthetic_count > 0:
        print(
            f"  Removing {old_synthetic_count} previous synthetic records (idempotent)"
        )

    print(f"  Output: {jsonl_path}")
    print(f"  Real records: {len(real_records)}")
    print()

    # Generate
    synthetic = generate_synthetic(args.api_key, jsonl_path)

    if not synthetic:
        print("\n  No synthetic records generated. Check API key and network.")
        sys.exit(1)

    # Write: real records + new synthetic
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in real_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        for rec in synthetic:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Summary
    all_records = real_records + synthetic
    label_counts = Counter(r["label"] for r in all_records)
    synthetic_counts = Counter(r["label"] for r in synthetic)

    print(f"\n{'=' * 60}")
    print("  GENERATION SUMMARY")
    print(f"{'=' * 60}")
    print(f"\n  Synthetic records generated: {len(synthetic)}")
    print("\n  Synthetic per class:")
    for label, count in synthetic_counts.most_common():
        print(f"    {label:<25s} {count:>4d}")

    print(f"\n{'=' * 60}")
    print("  COMBINED DATASET")
    print(f"{'=' * 60}")
    print(f"\n  Total records: {len(all_records)}")
    print("\n  Label distribution:")
    for label, count in label_counts.most_common():
        pct = 100 * count / len(all_records)
        real = sum(1 for r in real_records if r["label"] == label)
        syn = synthetic_counts.get(label, 0)
        print(f"    {label:<25s} {count:>4d}  ({pct:5.1f}%)  [real={real}, syn={syn}]")

    print(f"\n  Wrote {len(all_records)} records to {jsonl_path}")


if __name__ == "__main__":
    main()
