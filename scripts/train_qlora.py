from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from math_solver.chat_format import ChatTokenizer, MockChatTokenizer
from math_solver.config import ConfigError, ProjectConfig, load_config
from math_solver.data_io import read_text_csv
from math_solver.generation import GenerationError
from math_solver.inference import resolve_model
from math_solver.logging_utils import configure_logging
from math_solver.prompts import PromptError, load_prompt
from math_solver.qlora_config import QloraConfig, load_qlora_config
from math_solver.sft_data import SftDataError
from math_solver.sft_encode import (
    SftEncodingError,
    boundary_preview,
    data_fingerprint,
    encode_examples,
    load_sft_examples,
    validate_examples,
)
from math_solver.split import SplitError, apply_split, load_split

DEFAULT_CONFIG_PATH = Path("configs/base.yaml")
DEFAULT_QLORA_CONFIG_PATH = Path("configs/qlora.yaml")
HF_TOKENIZER = "hf"
MOCK_TOKENIZER = "mock"
BOUNDARY_WINDOW = 8

logger = logging.getLogger("train_qlora")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a QLoRA adapter on verified tool-use SFT data.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--qlora-config", type=Path, default=DEFAULT_QLORA_CONFIG_PATH)
    parser.add_argument("--data", type=Path, default=None, help="Override the SFT JSONL path from the QLoRA config")
    parser.add_argument("--tokenizer", choices=(HF_TOKENIZER, MOCK_TOKENIZER), default=HF_TOKENIZER)
    parser.add_argument("--dry-run", action="store_true", help="Validate, encode and print the plan without training")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    project = load_config(args.config)
    config = load_qlora_config(args.qlora_config)
    data_path = args.data or config.data
    if args.tokenizer == MOCK_TOKENIZER and not args.dry_run:
        raise ConfigError("--tokenizer mock is only for --dry-run")
    _, model_id = resolve_model(project.models, config.model)
    template = load_prompt(project.prompts.directory, config.prompt)
    examples = load_sft_examples(data_path)
    validate_examples(examples, template, _validation_frame(project))
    tokenizer = _tokenizer(args.tokenizer, model_id)
    encoded, stats = encode_examples(tokenizer, examples, config.max_seq_len)
    steps_per_epoch = config.steps_per_epoch(stats.examples)
    logger.info(
        "run=%s model=%s data=%s seed=%d examples=%d dropped_too_long=%d tokens=%d target_tokens=%d "
        "mean_len=%.1f max_len=%d effective_batch=%d steps_per_epoch=%d epochs=%d",
        config.run_name,
        model_id,
        data_path,
        config.seed,
        stats.examples,
        stats.dropped_too_long,
        stats.total_tokens,
        stats.target_tokens,
        stats.mean_tokens,
        stats.max_tokens,
        config.optimizer.effective_batch_size,
        steps_per_epoch,
        config.optimizer.epochs,
    )
    logger.info("examples per skill: %s", dict(sorted(Counter(item.skill for item in encoded).items())))
    logger.info("label boundary: %s", json.dumps(boundary_preview(tokenizer, encoded[0], BOUNDARY_WINDOW), ensure_ascii=False))
    adapters = [config.epoch_adapter_dir(epoch) for epoch in range(1, config.optimizer.epochs + 1)]
    logger.info("epoch adapters: %s", [str(path) for path in adapters])
    if args.dry_run:
        logger.info("dry run: stopping before loading the model")
        return 0
    from math_solver.qlora_trainer import train_adapter

    meta = _training_meta(config, model_id, data_path, stats)
    saved = train_adapter(config, model_id, tokenizer, encoded, examples, meta)
    logger.info("done: epoch adapters %s", [str(path) for path in saved])
    return 0


def _validation_frame(project: ProjectConfig) -> Any:
    _, val = apply_split(read_text_csv(project.paths.train_csv), load_split(project.paths.split_file))
    return val


def _tokenizer(kind: str, model_id: str) -> ChatTokenizer:
    if kind == MOCK_TOKENIZER:
        return MockChatTokenizer()
    from math_solver.hf_backend import load_tokenizer

    return load_tokenizer(model_id)


def _training_meta(config: QloraConfig, model_id: str, data_path: Path, stats: Any) -> dict[str, Any]:
    return {
        "run_name": config.run_name,
        "model_id": model_id,
        "data": str(data_path),
        "data_sha256": data_fingerprint(data_path),
        "examples": stats.examples,
        "config": json.loads(json.dumps(asdict(config), default=str)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)
    try:
        return run(args)
    except (
        ConfigError,
        PromptError,
        SftDataError,
        SftEncodingError,
        SplitError,
        GenerationError,
        FileNotFoundError,
        ValueError,
    ) as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
