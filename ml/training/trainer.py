"""LoRA fine-tuning trainer for the witness agent.

Uses PEFT + bitsandbytes for QLoRA training that fits in 4GB VRAM on
GTX 1650. The trainer loads the base Qwen 3.5-4B model in 4-bit,
applies LoRA adapters, trains on deposition Q&A data via trl's
SFTTrainer, and saves the adapter weights.

Note: Requires ``peft``, ``bitsandbytes``, and ``trl`` packages. These
are heavy dependencies only needed during training, not inference.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import structlog
import torch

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

    Uses PEFT's LoraConfig + bitsandbytes 4-bit quantisation and trl's
    SFTTrainer to fine-tune a LoRA adapter on deposition Q&A data.
    Designed to fit in 4GB VRAM.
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
        """Load base model in 4-bit and apply LoRA adapters via PEFT.

        Returns:
            Tuple of (model, tokenizer) ready for training.

        Raises:
            ImportError: If peft or bitsandbytes is not installed.
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import (
            LoraConfig as PeftLoraConfig,
            get_peft_model,
            prepare_model_for_kbit_training,
            TaskType,
        )

        cfg = self._config
        logger.info(
            "loading_base_model",
            model=cfg.model_name,
            max_length=cfg.max_seq_length,
            load_in_4bit=cfg.load_in_4bit,
        )

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        model = AutoModelForCausalLM.from_pretrained(
            cfg.model_name,
            quantization_config=bnb_config,
            device_map={"": 0},
            trust_remote_code=True,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            cfg.model_name,
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = prepare_model_for_kbit_training(model)

        if cfg.gradient_checkpointing:
            model.gradient_checkpointing_enable()

        logger.info(
            "applying_lora",
            rank=cfg.rank,
            alpha=cfg.lora_alpha,
            target_modules=cfg.target_modules,
        )

        lora_config = PeftLoraConfig(
            r=cfg.rank,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.target_modules,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )

        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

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
        from datasets import Dataset as HFDataset
        from trl import SFTConfig, SFTTrainer

        if self._model is None or self._tokenizer is None:
            self.setup_model()

        cfg = self._config
        save_dir = output_dir or cfg.output_dir
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        # Format datasets for SFTTrainer using the tokenizer's native
        # chat template (ChatML for Qwen: <|im_start|>role\n...<|im_end|>)
        def _format_example(example: dict) -> str:
            messages = example.get("messages", [])
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

        train_texts = [_format_example(ex) for ex in train_dataset]
        eval_texts = (
            [_format_example(ex) for ex in eval_dataset] if eval_dataset else None
        )

        train_ds = HFDataset.from_dict({"text": train_texts})
        eval_ds = HFDataset.from_dict({"text": eval_texts}) if eval_texts else None

        sft_config = SFTConfig(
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
            max_length=cfg.max_seq_length,
        )

        trainer = SFTTrainer(
            model=self._model,
            processing_class=self._tokenizer,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            args=sft_config,
            formatting_func=lambda x: x["text"],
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

        GGUF export requires merging the adapter into the base model and
        then converting with llama.cpp's ``convert_hf_to_gguf.py`` script.
        This method saves the merged fp16 model; run the llama.cpp converter
        separately::

            python llama.cpp/convert_hf_to_gguf.py \\
                ml/models/lora/witness_merged \\
                --outfile ml/models/lora/witness_merged.gguf \\
                --outtype q4_k_m

        Args:
            adapter_path: Path to saved adapter. Uses last training output
                if not specified.
            output_path: Path for the merged model directory.

        Returns:
            Path to the merged model directory.
        """
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter = adapter_path or self._config.output_dir
        logger.info("merging_adapter", adapter=adapter, output=output_path)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        base_model = AutoModelForCausalLM.from_pretrained(
            self._config.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base_model, adapter)
        merged = model.merge_and_unload()

        merged.save_pretrained(output_path)
        tokenizer = AutoTokenizer.from_pretrained(adapter)
        tokenizer.save_pretrained(output_path)

        logger.info("merged_model_saved", path=output_path)
        return output_path
