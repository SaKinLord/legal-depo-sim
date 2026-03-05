"""LoRA fine-tuning hyperparameters for Qwen 3.5-0.8B witness adapter.

All values are tuned for GTX 1650 (4GB VRAM) with QLoRA + Unsloth
gradient checkpointing. Do not increase batch size or sequence length
without verifying VRAM headroom.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class LoRAConfig:
    """QLoRA training configuration for the witness adapter.

    Attributes:
        model_name: HuggingFace model ID (Unsloth-compatible).
        rank: LoRA rank. Lower = fewer params, less VRAM.
        lora_alpha: LoRA scaling factor. Usually matches rank.
        lora_dropout: Dropout on LoRA layers. 0 for QLoRA.
        target_modules: Transformer modules to apply LoRA to.
        max_seq_length: Maximum sequence length during training.
        per_device_train_batch_size: Batch size per GPU.
        gradient_accumulation_steps: Effective batch = batch * accum.
        num_train_epochs: Training epochs.
        learning_rate: Peak learning rate after warmup.
        warmup_steps: Linear warmup steps.
        fp16: Use FP16 mixed precision. GTX 1650 supports this.
        bf16: Use BF16 mixed precision. GTX 1650 does NOT support this.
        load_in_4bit: Enable 4-bit QLoRA quantization.
        gradient_checkpointing: Checkpointing mode. "unsloth" is critical
            for fitting in 4GB VRAM.
        output_dir: Directory to save adapter weights.
    """

    model_name: str = os.environ.get("LORA_MODEL_NAME", "unsloth/Qwen3.5-0.8B")
    rank: int = int(os.environ.get("LORA_RANK", "8"))
    lora_alpha: int = int(os.environ.get("LORA_ALPHA", "8"))
    lora_dropout: float = 0.0
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    max_seq_length: int = 2048
    per_device_train_batch_size: int = int(os.environ.get("LORA_BATCH_SIZE", "2"))
    gradient_accumulation_steps: int = int(os.environ.get("LORA_GRAD_ACCUM", "4"))
    num_train_epochs: int = int(os.environ.get("LORA_EPOCHS", "3"))
    learning_rate: float = float(os.environ.get("LORA_LR", "2e-4"))
    warmup_steps: int = int(os.environ.get("LORA_WARMUP", "10"))
    fp16: bool = False
    bf16: bool = False  # GTX 1650 does NOT support bf16
    load_in_4bit: bool = True
    gradient_checkpointing: str = "unsloth"  # Critical for 4GB VRAM
    output_dir: str = os.environ.get("LORA_OUTPUT_DIR", "ml/models/lora/witness")
