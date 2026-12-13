from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from math_solver.adapter_upload import AdapterUploadError, collect_upload_files, upload_files
from math_solver.config import ConfigError, load_config
from math_solver.inference import resolve_model
from math_solver.logging_utils import configure_logging
from math_solver.qlora_config import load_qlora_config

DEFAULT_CONFIG_PATH = Path("configs/base.yaml")
DEFAULT_QLORA_CONFIG_PATH = Path("configs/qlora.yaml")
DEFAULT_CARD_DIR = Path("model_card")

logger = logging.getLogger("upload_adapter")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish one epoch adapter with its model card on Hugging Face.")
    parser.add_argument("--repo-id", required=True, help="Target model repo, <user>/<model>")
    parser.add_argument("--epoch", type=int, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--qlora-config", type=Path, default=DEFAULT_QLORA_CONFIG_PATH)
    parser.add_argument("--card-dir", type=Path, default=DEFAULT_CARD_DIR)
    parser.add_argument("--private", action="store_true", help="Create the repo as private; an existing repo is unchanged")
    parser.add_argument("--dry-run", action="store_true", help="Check and list the files without uploading")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    project = load_config(args.config)
    qlora = load_qlora_config(args.qlora_config)
    _, model_id = resolve_model(project.models, qlora.model)
    adapter_dir = qlora.epoch_adapter_dir(args.epoch)
    files = collect_upload_files(adapter_dir, args.card_dir, args.repo_id, model_id)
    for name, source in sorted(files.items()):
        size = len(source) if isinstance(source, bytes) else source.stat().st_size
        logger.info("file=%s bytes=%d", name, size)
    if args.dry_run:
        logger.info("dry run: nothing uploaded")
        return 0
    url = upload_files(files, args.repo_id, args.private, f"Upload {adapter_dir.name}")
    logger.info("uploaded: %s", url)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)
    try:
        return run(args)
    except (AdapterUploadError, ConfigError, OSError, ValueError) as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
