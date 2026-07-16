"""LoRA / SFT configuration (spec §9.1), framework-free.

Values are the pinned defaults; the actual LoraConfig/SFTConfig objects are built
inside the Modal training function (which imports peft/trl).
"""
from __future__ import annotations

from typing import Any

LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

LORA = {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": list(LORA_TARGET_MODULES)}

DEFAULTS = {
    "learning_rate": 1e-4,
    "epochs": 3.0,
    "max_seq_length": 1024,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 16,
    "warmup_ratio": 0.03,
    "lr_scheduler_type": "cosine",
}


def effective_batch_size(cfg: dict[str, Any] | None = None) -> int:
    c = {**DEFAULTS, **(cfg or {})}
    return c["per_device_train_batch_size"] * c["gradient_accumulation_steps"]
