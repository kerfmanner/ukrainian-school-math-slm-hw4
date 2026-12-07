from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from conftest import REPO_ROOT, MiniProject
from math_solver.chat_format import (
    END_OF_TURN_TOKEN,
    PROMPT_TOKENIZE_KWARGS,
    MockChatTokenizer,
    encode_text,
    render_generation_prompt,
)
from math_solver.data_io import read_text_csv
from math_solver.inference import Problem, render_problem_messages
from math_solver.prompts import load_prompt
from math_solver.qlora_config import load_qlora_config
from math_solver.sft_data import SftDataError
from math_solver.sft_encode import (
    IGNORE_INDEX,
    SftEncodingError,
    SftExample,
    encode_example,
    encode_examples,
    load_sft_examples,
    pad_batch,
    validate_examples,
)
from math_solver.split import apply_split, load_split
from math_solver.structured import ConfigError

PROMPT = "tool_use_python"
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train_qlora.py"
HF_BACKEND = REPO_ROOT / "src" / "math_solver" / "hf_backend.py"
REPLY = "Ділимо периметр на 4.\n```python\nanswer = 64 / 4\n```\n\nВідповідь: 16"


def _example(statement: str = "Периметр квадрата 64 м. Знайди сторону.", reply: str = REPLY) -> SftExample:
    template = load_prompt(REPO_ROOT / "prompts", PROMPT)
    problem = Problem(id="t1", skill="G-PERIM", skill_title="Периметр", statement=statement)
    messages = render_problem_messages(template, problem, None)
    return SftExample("t1", "G-PERIM", "Периметр", statement, (*messages, {"role": "assistant", "content": reply}))


def test_only_the_reply_and_end_of_turn_are_trained() -> None:
    tokenizer = MockChatTokenizer()
    example = _example()
    encoded = encode_example(tokenizer, example)
    inference_ids = encode_text(tokenizer, render_generation_prompt(tokenizer, example.messages[:-1]))
    prompt_length = len(inference_ids)
    assert list(encoded.input_ids[:prompt_length]) == inference_ids
    assert encoded.prompt_tokens == prompt_length
    assert set(encoded.labels[:prompt_length]) == {IGNORE_INDEX}
    assert encoded.labels[prompt_length:] == encoded.input_ids[prompt_length:]
    assert tokenizer.decode(list(encoded.input_ids[prompt_length:])) == REPLY + END_OF_TURN_TOKEN
    assert encoded.labels[-1] == tokenizer.convert_tokens_to_ids(END_OF_TURN_TOKEN)
    assert encoded.target_tokens == len(REPLY) + 1


def test_inference_prompt_ends_where_training_labels_start() -> None:
    tokenizer = MockChatTokenizer()
    encoded = encode_example(tokenizer, _example())
    split = encoded.prompt_tokens
    assert tokenizer.decode(list(encoded.input_ids[:split])).endswith("<start_of_turn>model\n")
    assert tokenizer.decode(list(encoded.input_ids[split : split + 6])) == REPLY[:6]


def test_hf_backend_uses_the_shared_prompt_rendering_and_tokenization() -> None:
    tree = ast.parse(HF_BACKEND.read_text(encoding="utf-8"))
    methods = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    format_calls = {_call_name(node) for node in ast.walk(methods["format_prompt"]) if isinstance(node, ast.Call)}
    generate_names = {node.id for node in ast.walk(methods["generate"]) if isinstance(node, ast.Name)}
    assert "render_generation_prompt" in format_calls
    assert "PROMPT_TOKENIZE_KWARGS" in generate_names
    assert PROMPT_TOKENIZE_KWARGS == {"add_special_tokens": False}


def test_template_that_rewrites_the_reply_is_rejected() -> None:
    class RewritingTokenizer(MockChatTokenizer):
        def apply_chat_template(self, conversation, *, tokenize=False, add_generation_prompt=False):
            turns = [{**turn, "content": turn["content"].replace("64", "65")} for turn in conversation]
            return super().apply_chat_template(turns, tokenize=tokenize, add_generation_prompt=add_generation_prompt)

    with pytest.raises(SftEncodingError, match="changed the assistant text"):
        encode_example(RewritingTokenizer(), _example(statement="Периметр квадрата 12 м."))


def test_long_examples_are_dropped_and_counted() -> None:
    tokenizer = MockChatTokenizer()
    short, long = _example(), _example(reply=REPLY + "\n" + "x" * 2000)
    kept, stats = encode_examples(tokenizer, [short, long], max_seq_len=len(encode_example(tokenizer, short).input_ids))
    assert [item.id for item in kept] == ["t1"] and stats.dropped_too_long == 1
    with pytest.raises(SftEncodingError, match="longer than"):
        encode_examples(tokenizer, [long], max_seq_len=10)


def test_pad_batch_pads_right_and_masks_padding() -> None:
    batch = pad_batch([{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]}, {"input_ids": [8], "labels": [8]}], pad_id=0)
    assert batch["input_ids"] == [[5, 6, 7], [8, 0, 0]]
    assert batch["labels"] == [[-100, 6, 7], [8, -100, -100]]
    assert batch["attention_mask"] == [[1, 1, 1], [1, 0, 0]]


def test_validate_examples_rejects_prompt_drift_and_val_rows(mini_project: MiniProject) -> None:
    template = load_prompt(REPO_ROOT / "prompts", PROMPT)
    _, val = apply_split(read_text_csv(mini_project.config.paths.train_csv), load_split(mini_project.config.paths.split_file))
    example = _example()
    validate_examples([example], template, val)
    drifted = SftExample(
        example.id,
        example.skill,
        example.skill_title,
        example.statement,
        ({"role": "user", "content": "інший запит"}, example.messages[-1]),
    )
    with pytest.raises(SftEncodingError, match="different version of prompt"):
        validate_examples([drifted], template, val)
    leaked = SftExample(str(val["id"].iloc[0]), *[getattr(example, name) for name in ("skill", "skill_title", "statement", "messages")])
    with pytest.raises(SftDataError, match="validation split"):
        validate_examples([leaked], template, val)


def test_repo_qlora_config_matches_the_requested_defaults() -> None:
    config = load_qlora_config(REPO_ROOT / "configs" / "qlora.yaml")
    assert (config.lora.r, config.lora.alpha, config.lora.dropout) == (16, 32, 0.05)
    assert config.optimizer.effective_batch_size == 16 and config.optimizer.epochs == 3
    assert config.optimizer.lr_scheduler == "cosine" and 1e-4 <= config.optimizer.learning_rate <= 2e-4
    assert config.precision == "4bit-fp32" and config.gradient_checkpointing and config.seed == 42
    assert config.epoch_adapter_dir(2).name == "mamaylm-tool-sft-v1-epoch2"
    assert "__" not in config.epoch_adapter_dir(1).name
    assert config.steps_per_epoch(1600) == 100 and config.steps_per_epoch(1601) == 101


@pytest.mark.parametrize("pattern", ["model.layers.0.self_attn.q_proj", "model.language_model.layers.3.mlp.down_proj"])
def test_lora_regex_targets_language_model_projections(pattern: str) -> None:
    import re

    regex = load_qlora_config(REPO_ROOT / "configs" / "qlora.yaml").lora.target_modules
    assert re.fullmatch(regex, pattern)
    assert not re.fullmatch(regex, "model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj")
    assert not re.fullmatch(regex, "model.language_model.embed_tokens")


def test_bad_run_name_is_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "qlora.yaml").read_text(encoding="utf-8"))
    raw["run_name"] = "bad__name"
    path = tmp_path / "qlora.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="run_name"):
        load_qlora_config(path)


def test_train_script_dry_run_with_mock_tokenizer(mini_project: MiniProject, tmp_path: Path) -> None:
    template = load_prompt(REPO_ROOT / "prompts", PROMPT)
    rows, _ = _train_rows(mini_project)
    data = tmp_path / "train.jsonl"
    payloads = []
    for row in rows[:4]:
        problem = Problem(id=row["id"], skill=row["skill"], skill_title=row["skill_title"], statement=row["statement"])
        reply = f"Рахую.\n```python\nanswer = {int(row['answer']) - 1} + 1\n```\n\nВідповідь: {row['answer']}"
        messages = [*render_problem_messages(template, problem, None), {"role": "assistant", "content": reply}]
        payloads.append({**{key: row[key] for key in ("id", "skill", "skill_title", "statement")}, "messages": messages})
    data.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in payloads), encoding="utf-8")
    assert [example.id for example in load_sft_examples(data)] == [item["id"] for item in payloads]
    config_path = _qlora_config(tmp_path, data)

    dry = _train(mini_project, config_path, "--tokenizer", "mock", "--dry-run")
    assert dry.returncode == 0, dry.stderr
    assert "examples=4 dropped_too_long=0" in dry.stderr and "dry run: stopping" in dry.stderr
    assert "mamaylm-tool-sft-v1-epoch3" in dry.stderr and '"first_trained": "Рахую.' in dry.stderr

    refused = _train(mini_project, config_path, "--tokenizer", "mock")
    assert refused.returncode == 1 and "only for --dry-run" in refused.stderr


def _train_rows(project: MiniProject) -> tuple[list[dict], object]:
    train, val = apply_split(read_text_csv(project.config.paths.train_csv), load_split(project.config.paths.split_file))
    return train.to_dict("records"), val


def _qlora_config(tmp_path: Path, data: Path) -> Path:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "qlora.yaml").read_text(encoding="utf-8"))
    raw.update(data=str(data), output_dir=str(tmp_path / "adapters"), max_seq_len=4096)
    path = tmp_path / "qlora.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _train(project: MiniProject, config_path: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(TRAIN_SCRIPT), "--config", str(project.config_path), "--qlora-config", str(config_path), *extra],
        capture_output=True,
        text=True,
        check=False,
        cwd=REPO_ROOT,
    )


def _call_name(node: ast.Call) -> str:
    return node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
