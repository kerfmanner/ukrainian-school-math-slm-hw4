from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from math_solver.config import ConfigError, load_config
from math_solver.generation import BACKENDS, GenerationError, GeneratorBackend, Precision, create_backend
from math_solver.inference import resolve_model
from math_solver.logging_utils import configure_logging
from math_solver.prompts import PromptError, load_prompt
from math_solver.run_records import RunRecordError
from math_solver.sft_data import SftBuildSummary, SftDataError, build_sft_dataset, load_hint_prompt, load_sft_config
from math_solver.split import SplitError

DEFAULT_CONFIG_PATH = Path("configs/base.yaml")
DEFAULT_SFT_CONFIG_PATH = Path("configs/sft_data.yaml")

logger = logging.getLogger("build_sft_data")


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build verified tool-use SFT data from train-split rows: self passes, a hint pass, filters, export."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--sft-config", type=Path, default=DEFAULT_SFT_CONFIG_PATH)
    parser.add_argument("--backend", choices=BACKENDS, default=None)
    parser.add_argument("--precision", choices=[precision.value for precision in Precision], default=None)
    parser.add_argument("--rows-per-skill", type=int, default=None, help="Use only the first N train rows per skill")
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Do not load a model; re-filter and re-export from finished pass files",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> SftBuildSummary:
    project = load_config(args.config)
    sft = load_sft_config(args.sft_config)
    _, model_id = resolve_model(project.models, sft.model)
    template = load_prompt(project.prompts.directory, sft.prompt)
    hint_prompt = load_hint_prompt(sft.hint_prompt)
    logger.info(
        "dataset=%s model=%s prompt=%s hint_prompt=%s seed=%d passes=%s export_only=%s",
        sft.name,
        model_id,
        template.name,
        hint_prompt.name,
        sft.seed,
        [spec.name for spec in sft.passes],
        args.export_only,
    )

    def backend_factory() -> GeneratorBackend:
        backend = create_backend(
            args.backend or project.inference.backend,
            model_id=model_id,
            adapter_path=None,
            precision=Precision(args.precision or project.inference.precision),
        )
        logger.info("backend=%s", backend.info)
        return backend

    return build_sft_dataset(
        project,
        sft,
        template,
        hint_prompt,
        model_id,
        None if args.export_only else backend_factory,
        rows_per_skill=args.rows_per_skill,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.log_level)
    try:
        summary = run(args)
    except (
        ConfigError,
        PromptError,
        SftDataError,
        SplitError,
        RunRecordError,
        GenerationError,
        FileNotFoundError,
        ValueError,
    ) as error:
        logger.error("%s", error)
        return 1
    logger.info("per-skill coverage before (self_*) and after (final_*) the hint pass:\n%s", summary.coverage.to_string(index=False))
    logger.info("rejections: %s", summary.rejections)
    logger.info("exported %d examples to %s (summary: %s)", summary.examples, summary.export_path, summary.summary_path)
    if summary.fallback_skills:
        logger.warning(
            "Weak skills below the coverage threshold after the hint pass (Qwen3 fallback candidates): %s",
            list(summary.fallback_skills),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
