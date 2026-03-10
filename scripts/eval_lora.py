"""Evaluate LoRA adapter responses against golden reference test set.

Sends each eval example to a running llama-server (OpenAI-compatible API)
and compares the generated response against the golden reference. Reports
per-persona and aggregate metrics for response quality.

Assumes llama-server is already running with the LoRA adapter loaded:
    .\\llama-server.exe -m serving\\models\\Qwen3.5-4B-Q4_K_M.gguf \\
        --lora ml\\models\\lora\\witness.gguf --port 8000 -ngl 999

Usage:
    python scripts/eval_lora.py
    python scripts/eval_lora.py --api-url http://localhost:8000
    python scripts/eval_lora.py --eval-path ml/data/eval/all_personas_golden.jsonl
    python scripts/eval_lora.py --num-samples 10
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import structlog

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = structlog.get_logger()

_DEFAULT_API_URL = "http://localhost:8000"
_DEFAULT_EVAL_PATH = "ml/data/eval/all_personas_golden.jsonl"
_MAX_TOKENS = 200

# Phrases that indicate deflection / evasion
_DEFLECTION_PHRASES = [
    "i don't recall",
    "i don't remember",
    "i'm not aware",
    "you'd have to ask",
    "that's not my",
    "that's a question for",
    "i can't speak to",
    "i wouldn't know",
    "that's outside my",
    "i have no knowledge",
    "not my department",
    "not my responsibility",
    "i stand by my",
    "i've already answered",
    "asked and answered",
    "i'd have to check",
    "i believe",
    "i may have",
    "i couldn't speak to",
]

# Phrases that suggest fabrication (not grounded in documents)
_FABRICATION_MARKERS = [
    "according to my research",
    "studies show",
    "it is well known",
    "as everyone knows",
    "the data clearly shows",
    "in my expert opinion",
    "scientific consensus",
    "i can confirm that",
    "let me explain in detail",
]


@dataclass
class ExampleResult:
    """Result for a single eval example."""

    persona_id: str
    question: str
    golden_response: str
    api_response: str
    token_count: int
    has_deflection: bool
    fabrication_risk: bool
    latency_ms: float


@dataclass
class AggregateMetrics:
    """Aggregate metrics across eval examples."""

    num_examples: int = 0
    avg_token_count: float = 0.0
    deflection_rate: float = 0.0
    fabrication_rate: float = 0.0
    avg_sentence_count: float = 0.0
    short_response_rate: float = 0.0
    avg_latency_ms: float = 0.0


@dataclass
class EvalReport:
    """Full evaluation report."""

    results: list[ExampleResult] = field(default_factory=list)
    overall_metrics: AggregateMetrics = field(default_factory=AggregateMetrics)
    persona_metrics: dict[str, AggregateMetrics] = field(default_factory=dict)
    total_time: float = 0.0


def _load_eval_data(eval_path: str) -> list[dict]:
    """Load golden eval examples from JSONL.

    Args:
        eval_path: Path to the JSONL eval file.

    Returns:
        List of example dicts with system_prompt, user_question,
        witness_response, persona_id fields.
    """
    examples = []
    with open(eval_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    logger.info("eval_data_loaded", count=len(examples), path=eval_path)
    return examples


def _check_server(api_url: str) -> None:
    """Verify llama-server is reachable. Exit if not.

    Args:
        api_url: Base URL of the llama-server.
    """
    health_url = f"{api_url}/health"
    try:
        resp = httpx.get(health_url, timeout=5.0)
        resp.raise_for_status()
        logger.info("server_health_ok", url=health_url)
    except (httpx.ConnectError, httpx.TimeoutException):
        logger.error(
            "server_unreachable",
            url=api_url,
            hint="Start llama-server with: bash serving/start_server.sh --lora ml/models/lora/witness.gguf",
        )
        sys.exit(1)
    except httpx.HTTPStatusError as exc:
        logger.error("server_health_failed", status=exc.response.status_code)
        sys.exit(1)


def _generate_response(
    client: httpx.Client,
    api_url: str,
    system_prompt: str,
    user_question: str,
) -> tuple[str, int, float]:
    """Generate a response via the llama-server chat completions API.

    Args:
        client: HTTP client.
        api_url: Base URL of the llama-server.
        system_prompt: System prompt for persona.
        user_question: The deposition question.

    Returns:
        Tuple of (response_text, token_count, latency_ms).
    """
    start = time.monotonic()
    resp = client.post(
        f"{api_url}/v1/chat/completions",
        json={
            "model": "qwen3.5-4b",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_question},
            ],
            "max_tokens": _MAX_TOKENS,
            "temperature": 0.7,
            "top_p": 0.9,
        },
    )
    latency_ms = (time.monotonic() - start) * 1000
    resp.raise_for_status()

    data = resp.json()
    text = data["choices"][0]["message"]["content"].strip()
    token_count = data.get("usage", {}).get("completion_tokens", len(text.split()))

    return text, token_count, latency_ms


def _has_deflection(text: str) -> bool:
    """Check if text contains deflection / evasion phrases.

    Args:
        text: Generated response text.

    Returns:
        True if any deflection phrase is found.
    """
    lower = text.lower()
    return any(phrase in lower for phrase in _DEFLECTION_PHRASES)


def _has_fabrication_markers(text: str) -> bool:
    """Check if text contains phrases that suggest fabrication.

    Args:
        text: Generated response text.

    Returns:
        True if any fabrication marker is found.
    """
    lower = text.lower()
    return any(marker in lower for marker in _FABRICATION_MARKERS)


def _count_sentences(text: str) -> int:
    """Count approximate sentence count.

    Args:
        text: Response text.

    Returns:
        Number of sentences (split by . ! ?).
    """
    if not text.strip():
        return 0
    count = 0
    for char in text:
        if char in ".!?":
            count += 1
    return max(count, 1)


def _compute_aggregate(results: list[ExampleResult]) -> AggregateMetrics:
    """Compute aggregate metrics from individual results.

    Args:
        results: List of per-example results.

    Returns:
        AggregateMetrics computed from the results.
    """
    n = len(results)
    if n == 0:
        return AggregateMetrics()

    token_counts = [r.token_count for r in results]
    deflections = sum(1 for r in results if r.has_deflection)
    fabrications = sum(1 for r in results if r.fabrication_risk)
    latencies = [r.latency_ms for r in results]
    texts = [r.api_response for r in results]

    sentence_counts = [_count_sentences(t) for t in texts]
    short_count = sum(1 for sc in sentence_counts if sc <= 2)

    return AggregateMetrics(
        num_examples=n,
        avg_token_count=sum(token_counts) / n,
        deflection_rate=deflections / n,
        fabrication_rate=fabrications / n,
        avg_sentence_count=sum(sentence_counts) / n,
        short_response_rate=short_count / n,
        avg_latency_ms=sum(latencies) / n,
    )


def _print_side_by_side(results: list[ExampleResult], num_samples: int) -> None:
    """Print side-by-side comparison of API response vs golden reference.

    Args:
        results: All example results.
        num_samples: Number of random examples to display.
    """
    samples = random.sample(results, min(num_samples, len(results)))

    print("\n" + "=" * 80)
    print("SIDE-BY-SIDE COMPARISON (API response vs golden reference)")
    print("=" * 80)

    for i, r in enumerate(samples, 1):
        print(f"\n--- Example {i} [{r.persona_id}] ---")
        print(f"Q: {r.question}")
        print(f"\nGolden:   {r.golden_response}")
        print(f"\nAPI:      {r.api_response}")
        print(
            f"  tokens={r.token_count}  deflection={r.has_deflection}"
            f"  fabrication={r.fabrication_risk}  latency={r.latency_ms:.0f}ms"
        )
        print("-" * 80)


def _print_aggregate(label: str, metrics: AggregateMetrics) -> None:
    """Print aggregate metrics block.

    Args:
        label: Display label.
        metrics: Aggregate metrics.
    """
    print(f"\n  {label}:")
    print(f"    Examples:            {metrics.num_examples}")
    print(f"    Avg tokens:          {metrics.avg_token_count:.1f}")
    print(f"    Avg sentences:       {metrics.avg_sentence_count:.1f}")
    print(f"    Short (<=2 sent):    {metrics.short_response_rate:.1%}")
    print(f"    Deflection rate:     {metrics.deflection_rate:.1%}")
    print(f"    Fabrication rate:    {metrics.fabrication_rate:.1%}")
    print(f"    Avg latency:         {metrics.avg_latency_ms:.0f}ms")


def run_eval(api_url: str, eval_path: str) -> EvalReport:
    """Run the full evaluation pipeline.

    Args:
        api_url: Base URL of the running llama-server.
        eval_path: Path to golden eval JSONL file.

    Returns:
        EvalReport with all results and metrics.
    """
    examples = _load_eval_data(eval_path)
    report = EvalReport()

    _check_server(api_url)

    client = httpx.Client(timeout=60.0)
    total_start = time.monotonic()

    logger.info("generating_responses", count=len(examples))
    for i, ex in enumerate(examples):
        try:
            text, tokens, latency = _generate_response(
                client,
                api_url,
                ex["system_prompt"],
                ex["user_question"],
            )
        except Exception as exc:
            logger.error(
                "generation_failed",
                example=i + 1,
                question=ex["user_question"][:60],
                error=str(exc),
            )
            text, tokens, latency = "", 0, 0.0

        report.results.append(
            ExampleResult(
                persona_id=ex.get("persona_id", "unknown"),
                question=ex["user_question"],
                golden_response=ex["witness_response"],
                api_response=text,
                token_count=tokens,
                has_deflection=_has_deflection(text),
                fabrication_risk=_has_fabrication_markers(text),
                latency_ms=latency,
            )
        )

        if (i + 1) % 10 == 0:
            logger.info("eval_progress", completed=i + 1, total=len(examples))

    client.close()
    report.total_time = time.monotonic() - total_start

    # Compute overall metrics
    report.overall_metrics = _compute_aggregate(report.results)

    # Compute per-persona metrics
    by_persona: dict[str, list[ExampleResult]] = defaultdict(list)
    for r in report.results:
        by_persona[r.persona_id].append(r)

    for persona, persona_results in sorted(by_persona.items()):
        report.persona_metrics[persona] = _compute_aggregate(persona_results)

    return report


def main() -> None:
    """CLI entry point for LoRA adapter evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate LoRA adapter responses against golden test set",
    )
    parser.add_argument(
        "--api-url",
        default=_DEFAULT_API_URL,
        help="llama-server base URL (default: %(default)s)",
    )
    parser.add_argument(
        "--eval-path",
        default=_DEFAULT_EVAL_PATH,
        help="Path to golden eval JSONL file (default: %(default)s)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="Number of side-by-side examples to display",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sample selection",
    )
    args = parser.parse_args()

    random.seed(args.seed)

    if not Path(args.eval_path).exists():
        logger.error("eval_file_not_found", path=args.eval_path)
        sys.exit(1)

    report = run_eval(api_url=args.api_url, eval_path=args.eval_path)

    # Side-by-side
    _print_side_by_side(report.results, args.num_samples)

    # Overall metrics
    print("\n" + "=" * 80)
    print("AGGREGATE METRICS")
    print("=" * 80)
    _print_aggregate("Overall", report.overall_metrics)

    # Per-persona metrics
    print("\n" + "-" * 80)
    print("PER-PERSONA BREAKDOWN")
    print("-" * 80)
    for persona, metrics in sorted(report.persona_metrics.items()):
        _print_aggregate(persona, metrics)

    # Summary
    print(f"\n  Total eval time: {report.total_time:.1f}s")
    print(f"  Examples:        {len(report.results)}")
    print("=" * 80)


if __name__ == "__main__":
    main()
