"""Generate witness training data for any persona via OpenRouter (Gemini Flash).

Extracts questions from labeled deposition data, generates persona-specific
responses via the OpenRouter API (Gemini 3 Flash Lite), and outputs JSONL
files for LoRA fine-tuning. Batches 10 questions per API call.

Usage:
    python scripts/generate_witness_data.py --persona hostile_cfo
    python scripts/generate_witness_data.py --persona cooperative_engineer
    python scripts/generate_witness_data.py --persona evasive_executive
    python scripts/generate_witness_data.py --persona hostile_cfo --validate-only
    python scripts/generate_witness_data.py --persona all
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import httpx
import structlog
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.training.dataset import _PERSONA_SAMPLES  # noqa: E402

logger = structlog.get_logger()

# ── OpenRouter config ──────────────────────────────────────────────────

API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "google/gemini-3.1-flash-lite-preview"
BATCH_SIZE = 10

ALL_PERSONAS = ["hostile_cfo", "cooperative_engineer", "evasive_executive"]

# ── Per-persona prompt config ─────────────────────────────────────────

# System prompts stored in each training record (used at inference time)
WITNESS_SYSTEM_PROMPTS: dict[str, str] = {
    "hostile_cfo": (
        "You are Robert Harrington, CFO at Meridian Technologies Inc.\n"
        "Personality: defensive, short answers, deflects blame\n"
        "Rules: Answer ONLY from documents. 1-2 sentences. Deflect blame."
    ),
    "cooperative_engineer": (
        "You are Sarah Chen, Senior Software Engineer at Meridian Technologies Inc.\n"
        "Personality: helpful, technical, precise\n"
        "Rules: Answer ONLY from documents. Be precise with dates and numbers."
    ),
    "evasive_executive": (
        "You are Michael Torres, VP of Operations at Meridian Technologies Inc.\n"
        "Personality: vague, non-committal, redirects\n"
        "Rules: Answer ONLY from documents. Be vague. Redirect when possible."
    ),
}

# Generation system prompts (instruct the LLM during data gen, NOT stored)
GENERATION_SYSTEM_PROMPTS: dict[str, str] = {
    "hostile_cfo": """\
You are Robert Harrington, CFO at Meridian Technologies Inc., being deposed.

Rules for your responses:
- 1-2 sentences ONLY. Never more.
- Defensive, uncooperative tone
- Deflect blame to other departments, committees, or subordinates
- Use "I don't recall" when the question asks about specifics
- Refer to standard procedures or other people when possible
- Never volunteer extra information
- Vary your deflection strategies — do not repeat the same phrases""",
    "cooperative_engineer": """\
You are Sarah Chen, Senior Software Engineer at Meridian Technologies Inc., being deposed.

Rules for your responses:
- 2-3 sentences. Be thorough but concise.
- Helpful, cooperative, technically precise tone
- Include specific dates, times, numbers, and document references when relevant
- Reference incident reports, commit SHAs, dashboards, or Jira tickets
- Be honest about what you know and don't know
- Volunteer relevant technical context without being asked
- Vary your technical references — do not repeat the same details""",
    "evasive_executive": """\
You are Michael Torres, VP of Operations at Meridian Technologies Inc., being deposed.

Rules for your responses:
- 1-2 sentences ONLY. Never more.
- Vague, non-committal tone
- Redirect to other people, processes, or departments
- Use "I'd have to check on that" or "I believe" hedging language
- Avoid giving specific dates, numbers, or direct answers
- Never confirm or deny anything directly
- Vary your evasion strategies — do not repeat the same phrases""",
}

# Batch user template (persona name filled in at runtime)
BATCH_USER_TEMPLATE = """\
Answer each numbered question below as {persona_desc} (1-2 sentences each, \
stay in character). Return ONLY a JSON array of strings where element i \
answers question i. Example: ["answer1", "answer2"]

{questions}"""

_PERSONA_DESCRIPTIONS: dict[str, str] = {
    "hostile_cfo": "Robert Harrington (hostile CFO under deposition, defensive)",
    "cooperative_engineer": "Sarah Chen (cooperative engineer under deposition, precise and helpful)",
    "evasive_executive": "Michael Torres (evasive VP under deposition, vague and redirecting)",
}

# ── Data loading ───────────────────────────────────────────────────────


def load_questions(data_dir: str = "data/training") -> list[str]:
    """Load and deduplicate questions from labeled deposition JSONL files.

    Args:
        data_dir: Directory containing source JSONL files.

    Returns:
        Deduplicated list of question texts.
    """
    questions: list[str] = []
    seen: set[str] = set()

    for path in sorted(Path(data_dir).glob("*.jsonl")):
        count = 0
        for line in path.read_text(encoding="utf-8").strip().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get("text", "").strip()
            if text and text not in seen:
                seen.add(text)
                questions.append(text)
                count += 1
        logger.info("loaded_questions", file=path.name, count=count)

    logger.info("total_unique_questions", total=len(questions))
    return questions


# ── Few-shot prompt construction ───────────────────────────────────────


def build_few_shot_messages(persona: str) -> list[dict[str, str]]:
    """Build few-shot examples from the persona's seed pairs.

    Args:
        persona: Persona ID (e.g. "hostile_cfo").

    Returns:
        List of user/assistant message dicts for the few-shot prompt.
    """
    samples = _PERSONA_SAMPLES[persona][0]["questions"]
    messages: list[dict[str, str]] = []
    for question, answer in samples:
        messages.append({"role": "user", "content": question})
        messages.append({"role": "assistant", "content": answer})
    return messages


# ── Response cleaning ──────────────────────────────────────────────────


def _strip_llm_artifacts(content: str) -> str:
    """Strip thinking tags from LLM output.

    Args:
        content: Raw LLM response text.

    Returns:
        Cleaned text with thinking tags removed.
    """
    if "<think>" in content:
        end = content.find("</think>")
        if end != -1:
            content = content[end + len("</think>") :].strip()
    return content


def _extract_json(text: str) -> str:
    """Extract JSON from possible markdown code blocks.

    Args:
        text: Text that may contain JSON wrapped in ```json ... ```.

    Returns:
        Extracted JSON string.
    """
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        parts = text.split("```")
        if len(parts) >= 3:
            text = parts[1].strip()
    return text


# ── LLM generation ─────────────────────────────────────────────────────


def generate_single(
    client: httpx.Client,
    question: str,
    few_shot: list[dict[str, str]],
    api_url: str,
    persona: str,
) -> str:
    """Generate a persona response for a single question (fallback).

    Args:
        client: HTTP client with OpenRouter auth headers.
        question: The deposition question text.
        few_shot: Pre-built few-shot message list.
        api_url: Chat completions endpoint URL.
        persona: Persona ID for system prompt selection.

    Returns:
        Generated witness response text.
    """
    messages = [
        {"role": "system", "content": GENERATION_SYSTEM_PROMPTS[persona]},
        *few_shot,
        {"role": "user", "content": question},
    ]

    resp = client.post(
        api_url,
        json={
            "model": MODEL,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 150,
        },
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()
    return _strip_llm_artifacts(content)


def generate_batch_call(
    client: httpx.Client,
    questions: list[str],
    few_shot: list[dict[str, str]],
    api_url: str,
    persona: str,
) -> list[str]:
    """Generate persona responses for up to BATCH_SIZE questions in one call.

    Sends all questions in a single prompt asking for a JSON array of
    response strings. Falls back to raising an exception if parsing fails,
    so the caller can retry individually.

    Args:
        client: HTTP client with OpenRouter auth headers.
        questions: List of deposition question texts (max BATCH_SIZE).
        few_shot: Pre-built few-shot message list.
        api_url: Chat completions endpoint URL.
        persona: Persona ID for system prompt and description.

    Returns:
        List of response strings, one per input question.

    Raises:
        ValueError: If response count doesn't match question count.
        json.JSONDecodeError: If response isn't valid JSON.
    """
    numbered = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
    persona_desc = _PERSONA_DESCRIPTIONS[persona]
    messages = [
        {"role": "system", "content": GENERATION_SYSTEM_PROMPTS[persona]},
        *few_shot,
        {
            "role": "user",
            "content": BATCH_USER_TEMPLATE.format(
                persona_desc=persona_desc,
                questions=numbered,
            ),
        },
    ]

    resp = client.post(
        api_url,
        json={
            "model": MODEL,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": len(questions) * 150,
        },
    )
    resp.raise_for_status()
    raw = resp.json()["choices"][0]["message"]["content"].strip()
    cleaned = _strip_llm_artifacts(raw)
    json_str = _extract_json(cleaned)
    results = json.loads(json_str)

    if not isinstance(results, list):
        raise ValueError(f"Expected JSON array, got {type(results).__name__}")

    if len(results) != len(questions):
        raise ValueError(f"Expected {len(questions)} responses, got {len(results)}")

    # Normalise: handle both string elements and {"response": "..."} dicts
    parsed: list[str] = []
    for r in results:
        if isinstance(r, str):
            parsed.append(r.strip())
        elif isinstance(r, dict):
            val = r.get("response") or r.get("answer") or next(iter(r.values()), "")
            parsed.append(str(val).strip())
        else:
            parsed.append(str(r).strip())

    return parsed


def _make_record(question: str, response: str, persona: str) -> dict:
    """Build a single training record dict.

    Args:
        question: The deposition question.
        response: The generated witness response.
        persona: Persona ID.

    Returns:
        Dict ready for JSONL serialization.
    """
    return {
        "system_prompt": WITNESS_SYSTEM_PROMPTS[persona],
        "user_question": question,
        "witness_response": response,
        "persona_id": persona,
    }


def generate_all(
    questions: list[str],
    client: httpx.Client,
    few_shot: list[dict[str, str]],
    api_url: str,
    persona: str,
    label: str,
    batch_size: int = BATCH_SIZE,
) -> list[dict]:
    """Generate persona responses, batching with single-question fallback.

    Sends questions in chunks of ``batch_size`` via
    ``generate_batch_call``. If a batch fails (bad JSON, wrong count),
    retries each question individually via ``generate_single``.

    Args:
        questions: Full list of deposition question texts.
        client: HTTP client with OpenRouter auth headers.
        few_shot: Pre-built few-shot message list.
        api_url: Chat completions endpoint URL.
        persona: Persona ID.
        label: Batch label for logging (e.g. "train" or "golden").
        batch_size: Questions per API call.

    Returns:
        List of training record dicts.
    """
    records: list[dict] = []
    total = len(questions)
    failed = 0

    for chunk_start in range(0, total, batch_size):
        chunk = questions[chunk_start : chunk_start + batch_size]

        try:
            responses = generate_batch_call(
                client,
                chunk,
                few_shot,
                api_url,
                persona,
            )
            for q, r in zip(chunk, responses):
                records.append(_make_record(q, r, persona))
        except Exception as exc:
            logger.warning(
                "batch_parse_failed",
                batch=label,
                persona=persona,
                chunk_start=chunk_start,
                chunk_size=len(chunk),
                error=str(exc),
            )
            # Fallback: try each question individually
            for q in chunk:
                try:
                    r = generate_single(client, q, few_shot, api_url, persona)
                    records.append(_make_record(q, r, persona))
                except Exception as exc2:
                    failed += 1
                    logger.warning(
                        "generation_failed",
                        batch=label,
                        persona=persona,
                        question=q[:60],
                        error=str(exc2),
                    )

        done = min(chunk_start + batch_size, total)
        if done % 100 < batch_size or done == total:
            logger.info(
                "generation_progress",
                batch=label,
                persona=persona,
                done=done,
                total=total,
                generated=len(records),
                failed=failed,
            )

    return records


# ── I/O helpers ────────────────────────────────────────────────────────


def write_jsonl(records: list[dict], path: Path) -> None:
    """Write records to a JSONL file.

    Args:
        records: List of dicts to serialize.
        path: Output file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info("wrote_jsonl", path=str(path), records=len(records))


# ── Validation ─────────────────────────────────────────────────────────


def validate_jsonl(path: str, expected_persona: str | None = None) -> bool:
    """Validate a JSONL file for correct format and content.

    Checks: valid JSON per line, required fields present,
    persona_id matches if specified, prints 3 random samples.

    Args:
        path: Path to JSONL file.
        expected_persona: If set, all records must have this persona_id.
            If None, any valid persona is accepted.

    Returns:
        True if all checks pass.
    """
    p = Path(path)
    if not p.exists():
        logger.error("file_not_found", path=path)
        return False

    records: list[dict] = []
    required = {"system_prompt", "user_question", "witness_response", "persona_id"}

    for i, line in enumerate(p.read_text(encoding="utf-8").strip().splitlines(), 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            logger.error("invalid_json", line=i, error=str(exc))
            return False

        missing = required - set(record.keys())
        if missing:
            logger.error("missing_fields", line=i, missing=sorted(missing))
            return False

        if expected_persona and record["persona_id"] != expected_persona:
            logger.error(
                "wrong_persona",
                line=i,
                expected=expected_persona,
                got=record["persona_id"],
            )
            return False

        records.append(record)

    # Log persona distribution
    persona_counts: dict[str, int] = {}
    for r in records:
        pid = r["persona_id"]
        persona_counts[pid] = persona_counts.get(pid, 0) + 1

    logger.info(
        "validation_passed",
        path=path,
        total_records=len(records),
        persona_distribution=persona_counts,
    )

    # Print 3 random samples
    samples = random.sample(records, min(3, len(records)))
    for i, s in enumerate(samples, 1):
        logger.info(
            "sample",
            n=i,
            persona=s["persona_id"],
            question=s["user_question"][:100],
            response=s["witness_response"][:100],
        )

    return True


# ── Per-persona generation ─────────────────────────────────────────────


def generate_persona(
    persona: str,
    args: argparse.Namespace,
    client: httpx.Client,
) -> None:
    """Generate training and golden eval data for a single persona.

    Args:
        persona: Persona ID (e.g. "hostile_cfo").
        args: Parsed CLI arguments.
        client: HTTP client with OpenRouter auth headers.
    """
    logger.info("generating_persona", persona=persona)

    output = Path(f"ml/data/training/{persona}_qa.jsonl")
    golden_output = Path(f"ml/data/eval/{persona}_golden.jsonl")

    # Load and split questions (same questions, different persona responses)
    questions = load_questions(args.data_dir)
    if not questions:
        logger.error("no_questions_found", data_dir=args.data_dir)
        sys.exit(1)

    random.shuffle(questions)
    golden_questions = questions[: args.golden_size]
    train_questions = questions[args.golden_size :]

    logger.info(
        "question_split",
        persona=persona,
        train=len(train_questions),
        golden=len(golden_questions),
    )

    few_shot = build_few_shot_messages(persona)
    logger.info(
        "generation_config",
        persona=persona,
        model=MODEL,
        few_shot_examples=len(few_shot) // 2,
        batch_size=args.batch_size,
    )

    train_records = generate_all(
        train_questions,
        client,
        few_shot,
        args.api_url,
        persona,
        "train",
        args.batch_size,
    )
    golden_records = generate_all(
        golden_questions,
        client,
        few_shot,
        args.api_url,
        persona,
        "golden",
        args.batch_size,
    )

    write_jsonl(train_records, output)
    write_jsonl(golden_records, golden_output)

    validate_jsonl(str(output), expected_persona=persona)
    validate_jsonl(str(golden_output), expected_persona=persona)


# ── Main ───────────────────────────────────────────────────────────────


def main() -> None:
    """Run witness training data generation pipeline."""
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Generate witness training data via OpenRouter",
    )
    parser.add_argument(
        "--persona",
        default="hostile_cfo",
        choices=[*ALL_PERSONAS, "all"],
        help="Persona to generate data for (default: hostile_cfo)",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate existing output files, skip generation",
    )
    parser.add_argument(
        "--golden-size",
        type=int,
        default=50,
        help="Number of held-out golden test examples (default: 50)",
    )
    parser.add_argument(
        "--data-dir",
        default="data/training",
        help="Directory containing source JSONL files",
    )
    parser.add_argument(
        "--api-url",
        default=API_URL,
        help="OpenAI-compatible chat completions endpoint",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Questions per API call (default: 10)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    random.seed(args.seed)

    personas = ALL_PERSONAS if args.persona == "all" else [args.persona]

    if args.validate_only:
        ok = True
        for persona in personas:
            output = f"ml/data/training/{persona}_qa.jsonl"
            golden = f"ml/data/eval/{persona}_golden.jsonl"
            ok = validate_jsonl(output, expected_persona=persona) and ok
            ok = validate_jsonl(golden, expected_persona=persona) and ok
        sys.exit(0 if ok else 1)

    # Validate API key
    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        logger.error(
            "missing_api_key",
            hint="Set OPENROUTER_API_KEY in .env or environment",
        )
        sys.exit(1)

    client = httpx.Client(
        timeout=120.0,
        headers={
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://github.com/SaKinLord/legal-depo-sim",
            "X-Title": "Legal Depo Sim",
        },
    )

    for persona in personas:
        generate_persona(persona, args, client)

    client.close()

    logger.info("generation_complete", personas=personas)


if __name__ == "__main__":
    main()
