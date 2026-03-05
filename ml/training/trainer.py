"""LoRA fine-tuning trainer for the witness agent.

Uses Unsloth for efficient QLoRA training that fits in 4GB VRAM on
GTX 1650. The trainer loads the base Qwen 3.5-0.8B model, applies
LoRA adapters, trains on deposition Q&A data, and exports the result.

Note: Requires `unsloth` and `trl` packages. These are heavy dependencies
that are only needed during training, not inference.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import structlog

from ml.training.config import LoRAConfig

logger = structlog.get_logger()


@dataclass
class TrainResult:
    """Result of a LoRA training run."""

    loss: float
    eval_loss: float
    train_time_seconds: float
    adapter_path: str


class LoRATrainer:
    """QLoRA trainer for witness agent adaptation.

    Wraps Unsloth's FastLanguageModel and trl's SFTTrainer to fine-tune
    a LoRA adapter on deposition Q&A data. Designed to fit in 4GB VRAM.
    """

    def __init__(self, config: LoRAConfig | None = None) -> None:
        """Initialise the trainer with LoRA config.

        Args:
            config: LoRA hyperparameters. Defaults to LoRAConfig().
        """
        self._config = config or LoRAConfig()
        self._model = None
        self._tokenizer = None
        logger.info(
            "lora_trainer_init",
            model=self._config.model_name,
            rank=self._config.rank,
            load_in_4bit=self._config.load_in_4bit,
        )

    def setup_model(self) -> tuple:
        """Load base model and apply LoRA adapters via Unsloth.

        Returns:
            Tuple of (model, tokenizer) ready for training.

        Raises:
            ImportError: If unsloth is not installed.
        """
        from unsloth import FastLanguageModel

        cfg = self._config
        logger.info(
            "loading_base_model",
            model=cfg.model_name,
            max_seq_length=cfg.max_seq_length,
            load_in_4bit=cfg.load_in_4bit,
        )

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.model_name,
            max_seq_length=cfg.max_seq_length,
            load_in_4bit=cfg.load_in_4bit,
        )

        logger.info(
            "applying_lora",
            rank=cfg.rank,
            alpha=cfg.lora_alpha,
            target_modules=cfg.target_modules,
        )

        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.rank,
            target_modules=cfg.target_modules,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            use_gradient_checkpointing=cfg.gradient_checkpointing,
        )

        self._model = model
        self._tokenizer = tokenizer
        return model, tokenizer

    def train(
        self,
        train_dataset: list[dict],
        eval_dataset: list[dict] | None = None,
        output_dir: str | None = None,
    ) -> TrainResult:
        """Run LoRA fine-tuning on the provided dataset.

        Args:
            train_dataset: List of chat-formatted training examples.
                Each has a "messages" key with role/content dicts.
            eval_dataset: Optional eval set for loss tracking.
            output_dir: Directory to save adapter weights. Defaults to
                config output_dir.

        Returns:
            TrainResult with training metrics and adapter path.
        """
        from trl import SFTTrainer
        from transformers import TrainingArguments

        if self._model is None or self._tokenizer is None:
            self.setup_model()

        cfg = self._config
        save_dir = output_dir or cfg.output_dir
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        # Format datasets for SFTTrainer
        def _format_example(example: dict) -> str:
            messages = example.get("messages", [])
            parts: list[str] = []
            for msg in messages:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "system":
                    parts.append(f"<|system|>\n{content}")
                elif role == "user":
                    parts.append(f"<|user|>\n{content}")
                elif role == "assistant":
                    parts.append(f"<|assistant|>\n{content}")
            return "\n".join(parts)

        train_texts = [_format_example(ex) for ex in train_dataset]
        eval_texts = (
            [_format_example(ex) for ex in eval_dataset] if eval_dataset else None
        )

        training_args = TrainingArguments(
            output_dir=save_dir,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            num_train_epochs=cfg.num_train_epochs,
            learning_rate=cfg.learning_rate,
            warmup_steps=cfg.warmup_steps,
            fp16=cfg.fp16,
            bf16=cfg.bf16,
            logging_steps=1,
            save_strategy="epoch",
            eval_strategy="epoch" if eval_texts else "no",
            report_to="mlflow",
        )

        trainer = SFTTrainer(
            model=self._model,
            tokenizer=self._tokenizer,
            train_dataset=train_texts,
            eval_dataset=eval_texts,
            args=training_args,
            max_seq_length=cfg.max_seq_length,
        )

        logger.info(
            "training_start",
            train_samples=len(train_texts),
            eval_samples=len(eval_texts) if eval_texts else 0,
            epochs=cfg.num_train_epochs,
        )

        start = time.monotonic()
        result = trainer.train()
        elapsed = time.monotonic() - start

        # Save adapter
        self._model.save_pretrained(save_dir)
        self._tokenizer.save_pretrained(save_dir)

        train_loss = result.training_loss if hasattr(result, "training_loss") else 0.0
        eval_loss = 0.0
        if eval_texts:
            eval_result = trainer.evaluate()
            eval_loss = eval_result.get("eval_loss", 0.0)

        logger.info(
            "training_complete",
            loss=train_loss,
            eval_loss=eval_loss,
            seconds=round(elapsed, 1),
            adapter_path=save_dir,
        )

        return TrainResult(
            loss=train_loss,
            eval_loss=eval_loss,
            train_time_seconds=round(elapsed, 1),
            adapter_path=save_dir,
        )

    def export_gguf(
        self,
        adapter_path: str | None = None,
        output_path: str = "ml/models/lora/witness_merged.gguf",
    ) -> str:
        """Merge LoRA adapter into base model and export as GGUF.

        Args:
            adapter_path: Path to saved adapter. Uses last training output
                if not specified.
            output_path: Path for the merged GGUF file.

        Returns:
            Path to the exported GGUF file.
        """
        from unsloth import FastLanguageModel

        adapter = adapter_path or self._config.output_dir
        logger.info("exporting_gguf", adapter=adapter, output=output_path)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        if self._model is not None:
            self._model.save_pretrained_gguf(
                output_path,
                self._tokenizer,
                quantization_method="q4_k_m",
            )
        else:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=adapter,
                max_seq_length=self._config.max_seq_length,
                load_in_4bit=True,
            )
            model.save_pretrained_gguf(
                output_path,
                tokenizer,
                quantization_method="q4_k_m",
            )

        logger.info("gguf_exported", path=output_path)
        return output_path
