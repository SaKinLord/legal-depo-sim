"""Prepare a balanced dataset for DeBERTa objection classifier fine-tuning.

Reads the combined JSONL training file, drops unknown labels, downsamples
the dominant "none" class, and outputs stratified train/val splits.

Usage:
    python -m ml.prepare_training_data
    python -m ml.prepare_training_data --max-none 150 --class-weights
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_INPUT = _PROJECT_ROOT / "data" / "training" / "depo_objections.jsonl"
_DEFAULT_OUTPUT_DIR = _PROJECT_ROOT / "ml" / "data"

# Labels to drop — not useful for training
_DROP_LABELS = {"objection_unspecified"}


def _load_records(path: Path) -> list[dict]:
    """Load JSONL records from disk."""
    records: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _downsample_none(
    records: list[dict],
    max_none: int,
    seed: int,
) -> list[dict]:
    """Downsample the 'none' class to at most max_none samples."""
    none_records = [r for r in records if r["label"] == "none"]
    other_records = [r for r in records if r["label"] != "none"]

    if len(none_records) <= max_none:
        return records

    rng = random.Random(seed)
    sampled_none = rng.sample(none_records, max_none)
    return other_records + sampled_none


def _stratified_split(
    records: list[dict],
    val_ratio: float,
    seed: int,
) -> tuple[list[dict], list[dict]]:
    """Split records into train/val with stratified sampling.

    Args:
        records: All records to split.
        val_ratio: Fraction for the validation set (e.g. 0.2).
        seed: Random seed for reproducibility.

    Returns:
        (train_records, val_records) tuple.
    """
    rng = random.Random(seed)

    # Group by label
    by_label: dict[str, list[dict]] = {}
    for r in records:
        by_label.setdefault(r["label"], []).append(r)

    train: list[dict] = []
    val: list[dict] = []

    for label, group in sorted(by_label.items()):
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val_ratio))
        val.extend(group[:n_val])
        train.extend(group[n_val:])

    # Shuffle within each split
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def _write_jsonl(records: list[dict], path: Path) -> None:
    """Write records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _print_distribution(records: list[dict], title: str) -> None:
    """Print label distribution for a set of records."""
    counts = Counter(r["label"] for r in records)
    print(f"\n  {title} ({len(records)} records):")
    for label, count in counts.most_common():
        pct = 100 * count / len(records)
        print(f"    {label:<25s} {count:>4d}  ({pct:5.1f}%)")


def _print_class_weights(records: list[dict]) -> None:
    """Compute and print inverse-frequency class weights."""
    counts = Counter(r["label"] for r in records)
    total = len(records)
    num_classes = len(counts)

    print("\n  Class weights (inverse frequency):")
    print("  Formula: total / (num_classes * class_count)")
    print(f"  total={total}, num_classes={num_classes}\n")

    weights: dict[str, float] = {}
    for label, count in counts.most_common():
        w = total / (num_classes * count)
        weights[label] = w
        print(f"    {label:<25s} count={count:>4d}  weight={w:.4f}")

    # Also print as a Python dict for easy copy-paste
    print("\n  weights = {")
    for label in sorted(weights):
        print(f'      "{label}": {weights[label]:.4f},')
    print("  }")


def main() -> None:
    """Prepare balanced train/val splits for DeBERTa fine-tuning."""
    parser = argparse.ArgumentParser(
        description="Prepare balanced DeBERTa training data from JSONL.",
    )
    parser.add_argument(
        "-i",
        "--input",
        default=str(_DEFAULT_INPUT),
        help="Input JSONL path (default: data/training/depo_objections.jsonl).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=str(_DEFAULT_OUTPUT_DIR),
        help="Output directory for train.jsonl and val.jsonl (default: ml/data/).",
    )
    parser.add_argument(
        "--max-none",
        type=int,
        default=100,
        help="Max samples for the 'none' class (default: 100).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--class-weights",
        action="store_true",
        help="Compute and print inverse-frequency class weights.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if not input_path.exists():
        print(f"[ERROR] Input not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    # 1. Load
    raw = _load_records(input_path)
    print(f"  Loaded {len(raw)} records from {input_path}")

    # 2. Drop unknown labels
    filtered = [r for r in raw if r["label"] not in _DROP_LABELS]
    dropped = len(raw) - len(filtered)
    print(f"  Dropped {dropped} records with labels {_DROP_LABELS}")

    # 3. Downsample none
    balanced = _downsample_none(filtered, args.max_none, args.seed)
    none_before = sum(1 for r in filtered if r["label"] == "none")
    none_after = sum(1 for r in balanced if r["label"] == "none")
    print(f"  Downsampled 'none': {none_before} -> {none_after}")
    print(f"  Balanced dataset: {len(balanced)} records")

    # 4. Stratified split
    train, val = _stratified_split(balanced, val_ratio=0.2, seed=args.seed)

    # 5. Write
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"
    _write_jsonl(train, train_path)
    _write_jsonl(val, val_path)

    # 6. Print distributions
    _print_distribution(train, "Train set")
    _print_distribution(val, "Val set")

    # 7. Class weights
    if args.class_weights:
        _print_class_weights(train)

    # Summary
    print("\n  Output:")
    print(f"    {train_path}  ({len(train)} records)")
    print(f"    {val_path}  ({len(val)} records)")


if __name__ == "__main__":
    main()
