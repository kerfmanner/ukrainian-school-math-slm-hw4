from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from math_solver.chat_format import (
    END_OF_TURN_TOKEN,
    ChatTokenizer,
    encode_text,
    render_conversation,
    render_generation_prompt,
)
from math_solver.inference import Problem, render_problem_messages
from math_solver.prompts import ASSISTANT_ROLE, ChatMessage, PromptTemplate
from math_solver.sft_data import require_no_val_overlap

IGNORE_INDEX = -100
REQUIRED_KEYS: tuple[str, ...] = ("id", "skill", "skill_title", "statement", "messages")


class SftEncodingError(ValueError):
    pass


@dataclass(frozen=True)
class SftExample:
    id: str
    skill: str
    skill_title: str
    statement: str
    messages: tuple[ChatMessage, ...]


@dataclass(frozen=True)
class EncodedExample:
    id: str
    skill: str
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]

    @property
    def prompt_tokens(self) -> int:
        return next((index for index, label in enumerate(self.labels) if label != IGNORE_INDEX), len(self.labels))

    @property
    def target_tokens(self) -> int:
        return len(self.labels) - self.prompt_tokens


@dataclass(frozen=True)
class EncodingStats:
    examples: int
    dropped_too_long: int
    total_tokens: int
    target_tokens: int
    max_tokens: int
    mean_tokens: float


def load_sft_examples(path: Path) -> list[SftExample]:
    if not path.is_file():
        raise FileNotFoundError(f"SFT data file not found: {path}")
    examples = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        missing = [key for key in REQUIRED_KEYS if key not in payload]
        if missing:
            raise SftEncodingError(f"{path}:{line_number}: missing keys {missing}")
        examples.append(
            SftExample(
                id=str(payload["id"]),
                skill=str(payload["skill"]),
                skill_title=str(payload["skill_title"]),
                statement=str(payload["statement"]),
                messages=tuple({"role": str(item["role"]), "content": str(item["content"])} for item in payload["messages"]),
            )
        )
    if not examples:
        raise SftEncodingError(f"{path} contains no examples")
    return examples


def data_fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_examples(examples: Sequence[SftExample], template: PromptTemplate, val: pd.DataFrame) -> None:
    require_no_val_overlap((example.id for example in examples), (example.statement for example in examples), val)
    for example in examples:
        if not example.messages or example.messages[-1]["role"] != ASSISTANT_ROLE:
            raise SftEncodingError(f"Example '{example.id}' must end with an assistant message")
        problem = Problem(id=example.id, skill=example.skill, skill_title=example.skill_title, statement=example.statement)
        expected = render_problem_messages(template, problem, None)
        if list(example.messages[:-1]) != expected:
            raise SftEncodingError(
                f"Example '{example.id}' was built from a different version of prompt '{template.name}'; "
                "rebuild the SFT data so training prompts match inference prompts"
            )


def encode_example(tokenizer: ChatTokenizer, example: SftExample) -> EncodedExample:
    messages = list(example.messages)
    prompt_text = render_generation_prompt(tokenizer, messages[:-1])
    full_text = render_conversation(tokenizer, messages)
    if not full_text.startswith(prompt_text):
        raise SftEncodingError(f"Example '{example.id}': the chat template renders the prompt differently with a reply")
    reply = full_text[len(prompt_text) :]
    end = reply.find(END_OF_TURN_TOKEN)
    if end < 0:
        raise SftEncodingError(f"Example '{example.id}': the rendered reply has no {END_OF_TURN_TOKEN} token")
    if reply[:end] != messages[-1]["content"].strip():
        raise SftEncodingError(f"Example '{example.id}': the chat template changed the assistant text")
    prompt_ids = encode_text(tokenizer, prompt_text)
    target_ids = encode_text(tokenizer, reply[: end + len(END_OF_TURN_TOKEN)])
    end_of_turn_id = int(tokenizer.convert_tokens_to_ids(END_OF_TURN_TOKEN))
    if not target_ids or target_ids[-1] != end_of_turn_id:
        raise SftEncodingError(f"Example '{example.id}': the reply does not end with the {END_OF_TURN_TOKEN} token id")
    return EncodedExample(
        id=example.id,
        skill=example.skill,
        input_ids=tuple(prompt_ids + target_ids),
        labels=tuple([IGNORE_INDEX] * len(prompt_ids) + target_ids),
    )


def encode_examples(
    tokenizer: ChatTokenizer,
    examples: Sequence[SftExample],
    max_seq_len: int,
) -> tuple[list[EncodedExample], EncodingStats]:
    encoded = [encode_example(tokenizer, example) for example in examples]
    kept = [item for item in encoded if len(item.input_ids) <= max_seq_len]
    if not kept:
        raise SftEncodingError(f"Every example is longer than max_seq_len={max_seq_len}")
    lengths = [len(item.input_ids) for item in kept]
    stats = EncodingStats(
        examples=len(kept),
        dropped_too_long=len(encoded) - len(kept),
        total_tokens=sum(lengths),
        target_tokens=sum(item.target_tokens for item in kept),
        max_tokens=max(lengths),
        mean_tokens=sum(lengths) / len(lengths),
    )
    return kept, stats


def pad_batch(features: Sequence[Mapping[str, Sequence[int]]], pad_id: int) -> dict[str, list[list[int]]]:
    width = max(len(feature["input_ids"]) for feature in features)
    batch: dict[str, list[list[int]]] = {"input_ids": [], "labels": [], "attention_mask": []}
    for feature in features:
        padding = width - len(feature["input_ids"])
        batch["input_ids"].append([*feature["input_ids"], *([pad_id] * padding)])
        batch["labels"].append([*feature["labels"], *([IGNORE_INDEX] * padding)])
        batch["attention_mask"].append([1] * len(feature["input_ids"]) + [0] * padding)
    return batch


def boundary_preview(tokenizer: ChatTokenizer, example: EncodedExample, window: int) -> dict[str, Any]:
    split = example.prompt_tokens
    return {
        "id": example.id,
        "prompt_tokens": split,
        "target_tokens": example.target_tokens,
        "last_masked": tokenizer.decode(list(example.input_ids[max(0, split - window) : split])),
        "first_trained": tokenizer.decode(list(example.input_ids[split : split + window])),
        "last_trained": tokenizer.decode(list(example.input_ids[-window:])),
    }
