"""Merge per-persona training data into a combined multi-persona dataset.

Combines individual persona JSONL files into a single shuffled dataset
for multi-persona LoRA fine-tuning, and merges golden eval sets.

Usage:
    python scripts/merge_persona_data.py
    python scripts/merge_persona_data.py --personas hostile_cfo cooperative_engineer
    python scripts/merge_persona_data.py --seed 123
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import structlog

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = structlog.get_logger()

ALL_PERSONAS = ["hostile_cfo", "cooperative_engineer", "evasive_executive"]

_TRAIN_DIR = Path("ml/data/training")
_EVAL_DIR = Path("ml/data/eval")
_MERGED_TRAIN = _TRAIN_DIR / "all_personas_qa.jsonl"
_MERGED_EVAL = _EVAL_DIR / "all_personas_golden.jsonl"


def _load_jsonl(path: Path) -> list[dict]:
    """Load records from a JSONL file.

    Args:
        path: Path to the JSONL file.

    Returns:
        List of parsed record dicts.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    records: list[dict] = []
    for line in path.read_text(encoding="utf-8").strip().splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def _write_jsonl(records: list[dict], path: Path) -> None:
    """Write records to a JSONL file.

    Args:
        records: List of dicts to serialize.
        path: Output file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _log_distribution(records: list[dict], label: str) -> None:
    """Log persona distribution for a dataset.

    Args:
        records: List of training/eval record dicts.
        label: Dataset label for logging (e.g. "train", "eval").
    """
    counts = Counter(r["persona_id"] for r in records)
    logger.info(
        "persona_distribution",
        dataset=label,
        total=len(records),
        **{persona: count for persona, count in sorted(counts.items())},
    )


def merge(personas: list[str], seed: int) -> None:
    """Merge per-persona JSONL files into combined datasets.

    Args:
        personas: List of persona IDs to merge.
        seed: Random seed for shuffle reproducibility.
    """
    random.seed(seed)

    # Merge training data
    train_records: list[dict] = []
    for persona in personas:
        path = _TRAIN_DIR / f"{persona}_qa.jsonl"
        records = _load_jsonl(path)
        logger.info("loaded_train", persona=persona, records=len(records))
        train_records.extend(records)

    random.shuffle(train_records)
    _write_jsonl(train_records, _MERGED_TRAIN)
    _log_distribution(train_records, "train")
    logger.info("wrote_merged_train", path=str(_MERGED_TRAIN), total=len(train_records))

    # Merge eval data
    eval_records: list[dict] = []
    for persona in personas:
        path = _EVAL_DIR / f"{persona}_golden.jsonl"
        records = _load_jsonl(path)
        logger.info("loaded_eval", persona=persona, records=len(records))
        eval_records.extend(records)

    random.shuffle(eval_records)
    _write_jsonl(eval_records, _MERGED_EVAL)
    _log_distribution(eval_records, "eval")
    logger.info("wrote_merged_eval", path=str(_MERGED_EVAL), total=len(eval_records))


def main() -> None:
    """CLI entry point for merging persona datasets."""
    parser = argparse.ArgumentParser(
        description="Merge per-persona training data into combined dataset",
    )
    parser.add_argument(
        "--personas",
        nargs="+",
        default=ALL_PERSONAS,
        choices=ALL_PERSONAS,
        help="Personas to merge (default: all three)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffle reproducibility",
    )
    args = parser.parse_args()

    merge(personas=args.personas, seed=args.seed)

    print(f"\nMerged training data: {_MERGED_TRAIN}")
    print(f"Merged eval data:     {_MERGED_EVAL}")


if __name__ == "__main__":
    main()
