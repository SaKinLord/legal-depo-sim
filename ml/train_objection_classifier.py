"""Fine-tune DeBERTa for objection classification on 4GB VRAM (GTX 1650).

Loads the balanced train/val splits from ml/data/, fine-tunes
MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli as a 7-class sequence
classifier, and saves the best model for use with the HuggingFace
pipeline("text-classification") API.

Usage:
    python -m ml.train_objection_classifier
    python -m ml.train_objection_classifier --dry-run
    python -m ml.train_objection_classifier --batch-size 2  # if OOM with 4
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import mlflow
import numpy as np
import structlog
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

logger = structlog.get_logger()

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DATA_DIR = _PROJECT_ROOT / "ml" / "data"
_MODEL_OUTPUT = _PROJECT_ROOT / "ml" / "models" / "objection-classifier"
_BASE_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

# Canonical label ordering — must be stable across train/inference
LABELS: list[str] = [
    "none",
    "hearsay",
    "leading",
    "compound",
    "speculation",
    "irrelevant",
    "asked_and_answered",
]
LABEL2ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {i: label for i, label in enumerate(LABELS)}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class ObjectionDataset(torch.utils.data.Dataset):
    """PyTorch dataset wrapping tokenised JSONL records."""

    def __init__(self, encodings: dict, labels: list[int]) -> None:
        """Initialise with HuggingFace tokeniser output and int labels.

        Args:
            encodings: Dict with input_ids, attention_mask tensors.
            labels: List of integer label IDs.
        """
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ---------------------------------------------------------------------------
# Weighted Trainer
# ---------------------------------------------------------------------------
class WeightedTrainer(Trainer):
    """Trainer subclass that applies class weights to CrossEntropyLoss."""

    def __init__(self, class_weights: torch.Tensor | None = None, **kwargs) -> None:
        """Initialise with optional class weight tensor.

        Args:
            class_weights: 1-D tensor of per-class weights.
            **kwargs: Forwarded to Trainer.__init__.
        """
        super().__init__(**kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Compute weighted cross-entropy loss.

        Args:
            model: The model being trained.
            inputs: Batch dict with input_ids, attention_mask, labels.
            return_outputs: Whether to also return model outputs.

        Returns:
            Loss tensor, or (loss, outputs) if return_outputs is True.
        """
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        if self.class_weights is not None:
            weight = self.class_weights.to(logits.device)
            loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
        else:
            loss_fn = torch.nn.CrossEntropyLoss()

        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load_jsonl(path: Path) -> list[dict]:
    """Load records from a JSONL file."""
    records: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _compute_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights.

    Args:
        labels: List of integer label IDs from the training set.
        num_classes: Total number of classes.

    Returns:
        1-D float tensor of shape (num_classes,).
    """
    counts = Counter(labels)
    total = len(labels)
    weights = torch.zeros(num_classes, dtype=torch.float32)
    for cls_id in range(num_classes):
        count = counts.get(cls_id, 1)
        weights[cls_id] = total / (num_classes * count)
    return weights


def _compute_metrics(eval_pred) -> dict[str, float]:
    """Compute accuracy and macro F1 for HuggingFace Trainer.

    Args:
        eval_pred: EvalPrediction with predictions and label_ids.

    Returns:
        Dict of metric name to value.
    """
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = (preds == labels).mean()
    f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return {"accuracy": float(acc), "f1_macro": float(f1)}


def _print_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    labels: list[str],
) -> None:
    """Print a formatted confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    # Header
    max_label = max(len(name) for name in labels)
    header = " " * (max_label + 2) + "  ".join(f"{name[:6]:>6s}" for name in labels)
    print("\n  Confusion Matrix (rows=true, cols=pred):\n")
    print(f"  {header}")
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:>6d}" for v in row)
        print(f"  {labels[i]:>{max_label}s}  {row_str}")


def main() -> None:
    """Fine-tune DeBERTa for objection classification."""
    parser = argparse.ArgumentParser(
        description="Fine-tune DeBERTa objection classifier (4GB VRAM).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Per-device train batch size (default: 4, use 2 if OOM).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs (default: 10).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
        help="Learning rate (default: 2e-5).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load data and print shapes without training.",
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow logging.",
    )
    args = parser.parse_args()

    # -----------------------------------------------------------------------
    # 1. Load data
    # -----------------------------------------------------------------------
    train_path = _DATA_DIR / "train.jsonl"
    val_path = _DATA_DIR / "val.jsonl"

    if not train_path.exists() or not val_path.exists():
        print(
            "[ERROR] train.jsonl and/or val.jsonl not found in ml/data/.\n"
            "Run: python -m ml.prepare_training_data",
            file=sys.stderr,
        )
        sys.exit(1)

    train_records = _load_jsonl(train_path)
    val_records = _load_jsonl(val_path)

    train_texts = [r["text"] for r in train_records]
    val_texts = [r["text"] for r in val_records]
    train_labels = [LABEL2ID[r["label"]] for r in train_records]
    val_labels = [LABEL2ID[r["label"]] for r in val_records]

    print(f"  Train: {len(train_texts)} samples")
    print(f"  Val:   {len(val_texts)} samples")
    print(f"  Labels: {len(LABELS)} classes — {LABELS}")

    # -----------------------------------------------------------------------
    # 2. Tokenise
    # -----------------------------------------------------------------------
    print(f"\n  Loading tokeniser: {_BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(_BASE_MODEL)

    print("  Tokenising...")
    train_enc = tokenizer(
        train_texts,
        truncation=True,
        padding=True,
        max_length=256,
    )
    val_enc = tokenizer(
        val_texts,
        truncation=True,
        padding=True,
        max_length=256,
    )

    train_dataset = ObjectionDataset(train_enc, train_labels)
    val_dataset = ObjectionDataset(val_enc, val_labels)

    print(
        f"  Train tokens shape: {len(train_enc['input_ids'])} x {len(train_enc['input_ids'][0])}"
    )
    print(
        f"  Val tokens shape:   {len(val_enc['input_ids'])} x {len(val_enc['input_ids'][0])}"
    )

    # -----------------------------------------------------------------------
    # 3. Class weights
    # -----------------------------------------------------------------------
    class_weights = _compute_class_weights(train_labels, len(LABELS))
    print("\n  Class weights:")
    for i, label in enumerate(LABELS):
        count = sum(1 for lbl in train_labels if lbl == i)
        print(f"    {label:<25s} count={count:>4d}  weight={class_weights[i]:.4f}")

    if args.dry_run:
        print("\n  [DRY RUN] Skipping training. Data loaded and verified.")
        return

    # -----------------------------------------------------------------------
    # 4. Load model
    # -----------------------------------------------------------------------
    print(f"\n  Loading model: {_BASE_MODEL}")
    model = AutoModelForSequenceClassification.from_pretrained(
        _BASE_MODEL,
        num_labels=len(LABELS),
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        ignore_mismatched_sizes=True,
    )

    # -----------------------------------------------------------------------
    # 5. Training arguments — tuned for 4GB VRAM
    # -----------------------------------------------------------------------
    output_dir = _PROJECT_ROOT / "ml" / "checkpoints" / "objection-classifier"

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=4,
        fp16=True,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=10,
        report_to="none",
        dataloader_pin_memory=False,
        seed=42,
    )

    # -----------------------------------------------------------------------
    # 6. MLflow setup
    # -----------------------------------------------------------------------
    if not args.no_mlflow:
        mlflow.set_tracking_uri("file:./ml/mlruns")
        mlflow.set_experiment("objection-classifier")
        mlflow.start_run(run_name="deberta-finetune")
        mlflow.log_params(
            {
                "base_model": _BASE_MODEL,
                "num_labels": len(LABELS),
                "batch_size": args.batch_size,
                "grad_accum": 4,
                "epochs": args.epochs,
                "lr": args.lr,
                "fp16": True,
                "max_length": 256,
                "train_samples": len(train_texts),
                "val_samples": len(val_texts),
            }
        )

    # -----------------------------------------------------------------------
    # 7. Train
    # -----------------------------------------------------------------------
    print("\n  Starting training...")
    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=_compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    train_result = trainer.train()

    # -----------------------------------------------------------------------
    # 8. Final evaluation
    # -----------------------------------------------------------------------
    print("\n  Evaluating best model on validation set...")
    eval_result = trainer.evaluate()

    print("\n  Validation metrics:")
    for k, v in sorted(eval_result.items()):
        if isinstance(v, float):
            print(f"    {k}: {v:.4f}")

    # Detailed classification report
    predictions = trainer.predict(val_dataset)
    preds = np.argmax(predictions.predictions, axis=-1)
    y_true = predictions.label_ids

    report = classification_report(
        y_true,
        preds,
        target_names=LABELS,
        digits=3,
        zero_division=0,
    )
    print(f"\n  Classification Report:\n{report}")

    _print_confusion_matrix(y_true.tolist(), preds.tolist(), LABELS)

    # -----------------------------------------------------------------------
    # 9. Save model
    # -----------------------------------------------------------------------
    print(f"\n  Saving model to {_MODEL_OUTPUT}")
    _MODEL_OUTPUT.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(_MODEL_OUTPUT))
    tokenizer.save_pretrained(str(_MODEL_OUTPUT))

    # Verify config has label mappings
    config_path = _MODEL_OUTPUT / "config.json"
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    config["label2id"] = LABEL2ID
    config["id2label"] = {str(k): v for k, v in ID2LABEL.items()}
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("  Model saved with label mappings in config.json")

    # -----------------------------------------------------------------------
    # 10. Log to MLflow
    # -----------------------------------------------------------------------
    if not args.no_mlflow:
        mlflow.log_metrics(
            {
                "val_accuracy": eval_result.get("eval_accuracy", 0),
                "val_f1_macro": eval_result.get("eval_f1_macro", 0),
                "train_loss": train_result.metrics.get("train_loss", 0),
            }
        )
        mlflow.log_artifact(str(config_path))
        mlflow.end_run()
        print("  MLflow run logged.")

    print("\n  Done. Load with:")
    print(
        '    pipe = pipeline("text-classification", model="ml/models/objection-classifier/")'
    )


if __name__ == "__main__":
    main()
