from __future__ import annotations

import inspect
import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import transformers
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from math_solver.chat_format import END_OF_TURN_TOKEN, ChatTokenizer, encode_text, render_generation_prompt
from math_solver.generation import FinishReason, GenerationError, Precision
from math_solver.health import CompletionCheck, assess_completion, is_garbage
from math_solver.hf_backend import load_model, native_bf16_supported
from math_solver.qlora_config import TRAINING_META_FILE, QloraConfig
from math_solver.sft_encode import EncodedExample, SftExample, pad_batch

TOKEN_TYPE_IDS_KEY = "token_type_ids"
GRADIENT_CHECKPOINTING_KWARGS: Mapping[str, Any] = {"use_reentrant": False}
LORA_BIAS = "none"
LORA_TASK_TYPE = "CAUSAL_LM"
OPTIMIZER = "adamw_torch"
SAVE_STRATEGY = "steps"
SANITY_PREVIEW_CHARS = 300

logger = logging.getLogger(__name__)


class TrainingError(RuntimeError):
    pass


class EncodedDataset(torch.utils.data.Dataset):
    def __init__(self, examples: Sequence[EncodedExample]) -> None:
        self._items = [{"input_ids": list(item.input_ids), "labels": list(item.labels)} for item in examples]

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self._items[index]


class PaddingCollator:
    def __init__(self, pad_id: int, with_token_type_ids: bool) -> None:
        self._pad_id = pad_id
        self._with_token_type_ids = with_token_type_ids

    def __call__(self, features: Sequence[Mapping[str, Sequence[int]]]) -> dict[str, torch.Tensor]:
        batch = {key: torch.tensor(value, dtype=torch.long) for key, value in pad_batch(features, self._pad_id).items()}
        if self._with_token_type_ids:
            batch[TOKEN_TYPE_IDS_KEY] = torch.zeros_like(batch["input_ids"])
        return batch


class EpochAdapterSaver(TrainerCallback):
    def __init__(self, config: QloraConfig, meta: Mapping[str, Any]) -> None:
        self._config = config
        self._meta = dict(meta)

    def on_epoch_end(self, args: Any, state: Any, control: Any, model: Any = None, **kwargs: Any) -> Any:
        epoch = int(round(state.epoch))
        path = self._config.epoch_adapter_dir(epoch)
        model.save_pretrained(str(path))
        meta = {**self._meta, "epoch": epoch, "global_step": state.global_step}
        (path / TRAINING_META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        logger.info("Saved epoch %d adapter to %s (global_step=%d)", epoch, path, state.global_step)
        return control


class FiniteLossGuard(TrainerCallback):
    def on_log(self, args: Any, state: Any, control: Any, logs: Mapping[str, float] | None = None, **kwargs: Any) -> Any:
        loss = (logs or {}).get("loss")
        if loss is not None and not math.isfinite(loss):
            raise TrainingError(f"Non-finite training loss {loss} at step {state.global_step}; check precision settings")
        return control


def train_adapter(
    config: QloraConfig,
    model_id: str,
    tokenizer: ChatTokenizer,
    examples: Sequence[EncodedExample],
    sanity_examples: Sequence[SftExample],
    meta: Mapping[str, Any],
) -> list[Path]:
    precision = Precision(config.precision)
    _require_precision_supported(precision)
    transformers.set_seed(config.seed)
    model = _prepare_model(config, model_id, precision)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise TrainingError("Tokenizer has no pad token id")
    with_token_type_ids = TOKEN_TYPE_IDS_KEY in inspect.signature(model.get_base_model().forward).parameters
    total_steps = config.steps_per_epoch(len(examples)) * config.optimizer.epochs
    trainer = Trainer(
        model=model,
        args=_training_arguments(config, precision, total_steps),
        train_dataset=EncodedDataset(examples),
        data_collator=PaddingCollator(int(pad_id), with_token_type_ids),
        callbacks=[EpochAdapterSaver(config, meta), FiniteLossGuard()],
    )
    checkpoint = get_last_checkpoint(str(config.checkpoints_dir)) if config.checkpoints_dir.is_dir() else None
    logger.info(
        "training: examples=%d total_steps=%d token_type_ids=%s resume_from=%s",
        len(examples),
        total_steps,
        with_token_type_ids,
        checkpoint,
    )
    trainer.train(resume_from_checkpoint=checkpoint)
    sanity_check(model, tokenizer, sanity_examples[: config.sanity_prompts], config.sanity_max_new_tokens)
    return [config.epoch_adapter_dir(epoch) for epoch in range(1, config.optimizer.epochs + 1)]


def sanity_check(model: Any, tokenizer: ChatTokenizer, examples: Sequence[SftExample], max_new_tokens: int) -> None:
    if not examples:
        return
    model.eval()
    end_of_turn_id = int(tokenizer.convert_tokens_to_ids(END_OF_TURN_TOKEN))
    issues = []
    for example in examples:
        prompt_ids = encode_text(tokenizer, render_generation_prompt(tokenizer, list(example.messages[:-1])))
        inputs = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
        with torch.inference_mode():
            output = model.generate(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=end_of_turn_id,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )
        tokens = output[0, len(prompt_ids) :].tolist()
        stopped = end_of_turn_id in tokens
        body = tokens[: tokens.index(end_of_turn_id)] if stopped else tokens
        text = tokenizer.decode(body, skip_special_tokens=True)
        finish = FinishReason.STOP if stopped else FinishReason.LENGTH
        found = assess_completion(CompletionCheck(text, finish, 0))
        issues.append(found)
        logger.info("sanity id=%s issues=%s completion=%r", example.id, sorted(found), text[:SANITY_PREVIEW_CHARS])
    if all(is_garbage(found) for found in issues):
        raise TrainingError("Every post-training sanity completion is empty, garbled or repetitive")


def _prepare_model(config: QloraConfig, model_id: str, precision: Precision) -> Any:
    model = load_model(model_id, precision)
    model.config.use_cache = False
    if precision is Precision.FOUR_BIT_FP32:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.gradient_checkpointing,
            gradient_checkpointing_kwargs=dict(GRADIENT_CHECKPOINTING_KWARGS),
        )
    elif config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(GRADIENT_CHECKPOINTING_KWARGS))
        model.enable_input_require_grads()
    lora = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=config.lora.target_modules,
        bias=LORA_BIAS,
        task_type=LORA_TASK_TYPE,
    )
    model = get_peft_model(model, lora)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    if trainable == 0:
        raise TrainingError(f"lora.target_modules '{config.lora.target_modules}' matched no trainable modules")
    logger.info("LoRA trainable parameters: %d of %d (%.3f%%)", trainable, total, 100 * trainable / total)
    return model


def _training_arguments(config: QloraConfig, precision: Precision, total_steps: int) -> TrainingArguments:
    optimizer = config.optimizer
    return TrainingArguments(
        output_dir=str(config.checkpoints_dir),
        per_device_train_batch_size=optimizer.per_device_batch_size,
        gradient_accumulation_steps=optimizer.gradient_accumulation_steps,
        num_train_epochs=optimizer.epochs,
        learning_rate=optimizer.learning_rate,
        lr_scheduler_type=optimizer.lr_scheduler,
        warmup_steps=math.ceil(total_steps * optimizer.warmup_ratio),
        weight_decay=optimizer.weight_decay,
        max_grad_norm=optimizer.max_grad_norm,
        logging_steps=config.logging_steps,
        logging_first_step=True,
        save_strategy=SAVE_STRATEGY,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        seed=config.seed,
        data_seed=config.seed,
        bf16=precision is Precision.BF16,
        fp16=False,
        gradient_checkpointing=False,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        optim=OPTIMIZER,
        report_to="none",
    )


def _require_precision_supported(precision: Precision) -> None:
    if not torch.cuda.is_available():
        raise GenerationError("QLoRA training needs a CUDA GPU")
    if precision is Precision.BF16 and not native_bf16_supported():
        raise GenerationError("precision bf16 needs native bfloat16 support; use 4bit-fp32 on a T4")

