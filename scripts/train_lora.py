"""CLI entry point for LoRA fine-tuning the witness adapter.

Usage:
    python scripts/train_lora.py              # Generate sample data + train
    python scripts/train_lora.py --sample-only  # Only generate sample data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import structlog

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml.training.config import LoRAConfig
from ml.training.dataset import DepositionDataset
from ml.training.trainer import LoRATrainer

logger = structlog.get_logger()

_DEFAULT_DATA_PATH = "ml/data/training/sample_deposition_qa.jsonl"


def main() -> None:
    """Run LoRA fine-tuning pipeline."""
    parser = argparse.ArgumentParser(
        description="Fine-tune LoRA adapter for the witness agent"
    )
    parser.add_argument(
        "--sample-only",
        action="store_true",
        help="Only generate sample training data, skip training",
    )
    parser.add_argument(
        "--data-path",
        default=_DEFAULT_DATA_PATH,
        help="Path to training JSONL file",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override adapter output directory",
    )
    args = parser.parse_args()

    # Generate sample data if none exists
    data_path = Path(args.data_path)
    if not data_path.exists():
        logger.info("generating_sample_data", path=str(data_path))
        DepositionDataset.create_sample_data(str(data_path))

    if args.sample_only:
        logger.info("sample_only_mode_complete")
        return

    # Load and split data
    dataset = DepositionDataset.load_training_data(str(data_path))
    if not dataset:
        logger.error("no_training_data")
        sys.exit(1)

    train_set, eval_set = DepositionDataset.split_dataset(dataset)
    logger.info(
        "dataset_split",
        train=len(train_set),
        eval=len(eval_set),
    )

    # Set up MLflow tracking
    try:
        from ml.tracking import DepositionTracker
        tracker = DepositionTracker(experiment_name="witness-lora-training")
        tracker.start_run(
            session_id="lora-train",
            persona_id="all",
            scenario_type="fine_tuning",
        )
    except Exception:
        logger.warning("mlflow_tracking_unavailable", exc_info=True)
        tracker = None

    # Train
    config = LoRAConfig()
    if args.output_dir:
        config.output_dir = args.output_dir

    trainer = LoRATrainer(config)
    result = trainer.train(train_set, eval_set)

    # Log results
    logger.info(
        "training_results",
        loss=result.loss,
        eval_loss=result.eval_loss,
        time_seconds=result.train_time_seconds,
        adapter_path=result.adapter_path,
    )

    if tracker:
        tracker.log_session_metrics(
            final_scores={
                "train_loss": result.loss,
                "eval_loss": result.eval_loss,
            },
            total_turns=0,
            total_duration_ms=result.train_time_seconds * 1000,
        )
        tracker.log_model_info(
            model_name=config.model_name,
            quantization="QLoRA-4bit",
            vram_usage_mb=2800.0,
        )
        tracker.end_run()

    print(f"\nTraining complete.")
    print(f"  Loss:        {result.loss:.4f}")
    print(f"  Eval loss:   {result.eval_loss:.4f}")
    print(f"  Time:        {result.train_time_seconds:.1f}s")
    print(f"  Adapter:     {result.adapter_path}")


if __name__ == "__main__":
    main()
