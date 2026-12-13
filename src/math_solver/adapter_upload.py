from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from math_solver.prompts import placeholders, substitute
from math_solver.qlora_config import TRAINING_META_FILE

ADAPTER_CONFIG_FILE = "adapter_config.json"
ADAPTER_WEIGHTS_FILE = "adapter_model.safetensors"
MODEL_CARD_FILE = "README.md"
NOTICE_FILE = "NOTICE"
ADAPTER_FILES: tuple[str, ...] = (ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE, TRAINING_META_FILE)
BASE_MODEL_KEY = "base_model_name_or_path"
REPO_ID_KEY = "repo_id"
REPO_ID_PATTERN = re.compile(r"^[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*$")


class AdapterUploadError(ValueError):
    pass


def collect_upload_files(
    adapter_dir: Path, card_dir: Path, repo_id: str, expected_base_model: str
) -> dict[str, Path | bytes]:
    if not REPO_ID_PATTERN.match(repo_id):
        raise AdapterUploadError(f"repo id must look like '<user>/<model>', got '{repo_id}'")
    sources = [*(adapter_dir / name for name in ADAPTER_FILES), card_dir / MODEL_CARD_FILE, card_dir / NOTICE_FILE]
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        raise AdapterUploadError(f"Missing files: {missing}")
    _check_base_model(adapter_dir / ADAPTER_CONFIG_FILE, expected_base_model)
    files: dict[str, Path | bytes] = {name: adapter_dir / name for name in ADAPTER_FILES}
    files[NOTICE_FILE] = card_dir / NOTICE_FILE
    files[MODEL_CARD_FILE] = render_model_card(card_dir / MODEL_CARD_FILE, repo_id).encode("utf-8")
    return files


def render_model_card(path: Path, repo_id: str) -> str:
    text = path.read_text(encoding="utf-8")
    if placeholders(text) != {REPO_ID_KEY}:
        raise AdapterUploadError(f"{path} must use exactly the placeholder '{REPO_ID_KEY}', found {placeholders(text)}")
    return substitute(text, {REPO_ID_KEY: repo_id})


def upload_files(files: Mapping[str, Path | bytes], repo_id: str, private: bool, commit_message: str) -> str:
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    operations = [
        CommitOperationAdd(path_in_repo=name, path_or_fileobj=source if isinstance(source, bytes) else str(source))
        for name, source in files.items()
    ]
    commit: Any = api.create_commit(repo_id, operations, commit_message=commit_message, repo_type="model")
    return str(commit.commit_url)


def _check_base_model(config_path: Path, expected: str) -> None:
    found = json.loads(config_path.read_text(encoding="utf-8")).get(BASE_MODEL_KEY)
    if found != expected:
        raise AdapterUploadError(f"{config_path} has {BASE_MODEL_KEY}='{found}', expected '{expected}'")
