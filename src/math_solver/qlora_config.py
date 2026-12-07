from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from math_solver.generation import Precision
from math_solver.structured import ConfigError, build_dataclass, load_yaml_mapping

RUN_NAME_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
LR_SCHEDULERS = frozenset({"cosine", "linear", "constant_with_warmup"})
CHECKPOINTS_SUBDIR = "checkpoints"
EPOCH_SUFFIX = "-epoch"
TRAINING_META_FILE = "training_meta.json"


@dataclass(frozen=True)
class LoraSettings:
    r: int
    alpha: int
    dropout: float
    target_modules: str

    def __post_init__(self) -> None:
        if self.r < 1 or self.alpha < 1:
            raise ConfigError("lora.r and lora.alpha must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ConfigError(f"lora.dropout must be in [0, 1), got {self.dropout}")
        try:
            re.compile(self.target_modules)
        except re.error as error:
            raise ConfigError(f"lora.target_modules is not a valid regex: {error}") from error


@dataclass(frozen=True)
class OptimizerSettings:
    learning_rate: float
    lr_scheduler: str
    warmup_ratio: float
    weight_decay: float
    max_grad_norm: float
    epochs: int
    per_device_batch_size: int
    gradient_accumulation_steps: int

    def __post_init__(self) -> None:
        if not 0.0 < self.learning_rate < 1.0:
            raise ConfigError(f"optimizer.learning_rate must be in (0, 1), got {self.learning_rate}")
        if self.lr_scheduler not in LR_SCHEDULERS:
            raise ConfigError(f"optimizer.lr_scheduler must be one of {sorted(LR_SCHEDULERS)}")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ConfigError(f"optimizer.warmup_ratio must be in [0, 1), got {self.warmup_ratio}")
        if min(self.epochs, self.per_device_batch_size, self.gradient_accumulation_steps) < 1:
            raise ConfigError("optimizer.epochs, per_device_batch_size and gradient_accumulation_steps must be >= 1")

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_batch_size * self.gradient_accumulation_steps


@dataclass(frozen=True)
class QloraConfig:
    run_name: str
    model: str
    prompt: str
    data: Path
    output_dir: Path
    precision: str
    seed: int
    max_seq_len: int
    gradient_checkpointing: bool
    logging_steps: int
    save_steps: int
    save_total_limit: int
    sanity_prompts: int
    sanity_max_new_tokens: int
    lora: LoraSettings
    optimizer: OptimizerSettings

    def __post_init__(self) -> None:
        if not RUN_NAME_PATTERN.match(self.run_name):
            raise ConfigError(f"run_name '{self.run_name}' must be lowercase words joined by single dashes")
        if self.precision not in {Precision.FOUR_BIT_FP32.value, Precision.BF16.value}:
            raise ConfigError(f"precision must be '{Precision.FOUR_BIT_FP32.value}' or '{Precision.BF16.value}'")
        for name in ("max_seq_len", "logging_steps", "save_steps", "save_total_limit", "sanity_max_new_tokens"):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.sanity_prompts < 0:
            raise ConfigError(f"sanity_prompts must be >= 0, got {self.sanity_prompts}")

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.run_name

    @property
    def checkpoints_dir(self) -> Path:
        return self.run_dir / CHECKPOINTS_SUBDIR

    def epoch_adapter_dir(self, epoch: int) -> Path:
        return self.run_dir / f"{self.run_name}{EPOCH_SUFFIX}{epoch}"

    def steps_per_epoch(self, examples: int) -> int:
        batches = math.ceil(examples / self.optimizer.per_device_batch_size)
        return math.ceil(batches / self.optimizer.gradient_accumulation_steps)


def load_qlora_config(path: Path) -> QloraConfig:
    return build_dataclass(QloraConfig, load_yaml_mapping(path))
