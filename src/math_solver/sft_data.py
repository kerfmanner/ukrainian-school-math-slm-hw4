from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from math_solver.config import ProjectConfig
from math_solver.data_io import read_text_csv, require_columns
from math_solver.evaluate import is_exact_match
from math_solver.generation import FinishReason, GeneratorBackend, SamplingConfig
from math_solver.health import CompletionCheck, assess_completion, is_garbage
from math_solver.inference import TRAIN_SPLIT, Problem, RunSettings, render_problem_messages, run_generation
from math_solver.prompts import (
    ASSISTANT_ROLE,
    USER_ROLE,
    ChatMessage,
    PromptTemplate,
    placeholders,
    substitute,
)
from math_solver.run_records import CompletionStats, RunRecord, read_records, require_consistent_signature
from math_solver.sft_filters import (
    canonicalize_completion,
    code_key,
    half_up_violation,
    is_literal_answer,
    leaked_phrase,
)
from math_solver.split import apply_split, load_split
from math_solver.structured import ConfigError, build_dataclass, load_yaml_mapping
from math_solver.tool_use import (
    ExecutionStatus,
    SandboxSettings,
    ToolExecutionResult,
    extract_python_code,
    solve_batch_with_tool,
)

ALL_SCOPE = "all"
WEAK_SCOPE = "weak"
SCOPES = frozenset({ALL_SCOPE, WEAK_SCOPE})
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_]*$")
HINT_PROMPT_SEPARATOR = "+"
HINT_PLACEHOLDER = "hint"
STEPS_PLACEHOLDER = "steps"
EXPORT_FILE = "train.jsonl"
SUMMARY_FILE = "summary.json"
RUN_FILE_SUFFIX = ".jsonl"
SEED_HEX_DIGITS = 8
TRAIN_COLUMNS: tuple[str, ...] = ("id", "skill", "skill_title", "statement", "answer", "hints", "steps")
REASON_TRUNCATED = "truncated"
REASON_GARBAGE = "garbage"
REASON_WRONG = "wrong_answer"
REASON_LITERAL = "literal_answer"
REASON_ROUNDING = "rounding"
REASON_LEAK = "hint_leak"
REASON_MARKER = "marker_before_code"
SANDBOX_REASON_PREFIX = "sandbox_"
SELF_COLUMNS_PREFIX = "self"
FINAL_COLUMNS_PREFIX = "final"

logger = logging.getLogger(__name__)


class SftDataError(ValueError):
    pass


@dataclass(frozen=True)
class GenerationPass:
    name: str
    use_hints: bool
    scope: str
    num_samples: int
    temperature: float
    batch_size: int

    def __post_init__(self) -> None:
        if not NAME_PATTERN.match(self.name):
            raise ConfigError(f"pass name '{self.name}' must match {NAME_PATTERN.pattern}")
        if self.scope not in SCOPES:
            raise ConfigError(f"pass '{self.name}': scope must be one of {sorted(SCOPES)}, got '{self.scope}'")
        if self.num_samples < 1 or self.batch_size < 1:
            raise ConfigError(f"pass '{self.name}': num_samples and batch_size must be >= 1")
        if self.num_samples > 1 and self.temperature <= 0:
            raise ConfigError(f"pass '{self.name}': num_samples > 1 needs temperature > 0")


@dataclass(frozen=True)
class BalanceSettings:
    strong_per_row: int
    weak_max_distinct: int
    weak_min_copies: int

    def __post_init__(self) -> None:
        if min(self.strong_per_row, self.weak_max_distinct, self.weak_min_copies) < 1:
            raise ConfigError("balance values must be >= 1")


@dataclass(frozen=True)
class FilterSettings:
    leak_phrases: tuple[str, ...]
    half_up_skills: tuple[str, ...]

    def __post_init__(self) -> None:
        if any(not phrase.strip() for phrase in self.leak_phrases):
            raise ConfigError("filters.leak_phrases must not contain empty phrases")


@dataclass(frozen=True)
class SftDataConfig:
    name: str
    model: str
    prompt: str
    hint_prompt: Path
    output_dir: Path
    weak_skills: tuple[str, ...]
    max_new_tokens: int
    seed: int
    coverage_threshold: float
    passes: tuple[GenerationPass, ...]
    balance: BalanceSettings
    filters: FilterSettings

    def __post_init__(self) -> None:
        if not NAME_PATTERN.match(self.name):
            raise ConfigError(f"name '{self.name}' must match {NAME_PATTERN.pattern}")
        if not self.passes:
            raise ConfigError("passes must not be empty")
        names = [spec.name for spec in self.passes]
        if len(set(names)) != len(names):
            raise ConfigError(f"pass names must be unique, got {names}")
        if self.max_new_tokens < 1:
            raise ConfigError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if not 0.0 < self.coverage_threshold <= 1.0:
            raise ConfigError(f"coverage_threshold must be in (0, 1], got {self.coverage_threshold}")

    @property
    def dataset_dir(self) -> Path:
        return self.output_dir / self.name

    @property
    def export_path(self) -> Path:
        return self.dataset_dir / EXPORT_FILE

    @property
    def summary_path(self) -> Path:
        return self.dataset_dir / SUMMARY_FILE

    def pass_path(self, spec: GenerationPass) -> Path:
        return self.dataset_dir / f"{spec.name}{RUN_FILE_SUFFIX}"

    def pass_seed(self, spec: GenerationPass) -> int:
        digest = hashlib.sha256(f"{self.seed}:{spec.name}".encode("utf-8")).hexdigest()
        return int(digest[:SEED_HEX_DIGITS], 16)


@dataclass(frozen=True)
class TrainRow:
    id: str
    skill: str
    skill_title: str
    statement: str
    answer: str
    hints: tuple[str, ...]
    steps: tuple[str, ...]

    @property
    def problem(self) -> Problem:
        return Problem(id=self.id, skill=self.skill, skill_title=self.skill_title, statement=self.statement)


@dataclass(frozen=True)
class HintPrompt:
    name: str
    description: str
    hints_header: str
    hint_item: str
    steps_block: str
    closing: str
    steps_separator: str = ", "
    skill_guidance: dict[str, str] = field(default_factory=dict)
    references: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_exact_placeholders(self.hint_item, {HINT_PLACEHOLDER}, "hint_item")
        _require_exact_placeholders(self.steps_block, {STEPS_PLACEHOLDER}, "steps_block")
        for location, text in {"hints_header": self.hints_header, "closing": self.closing, **self.skill_guidance}.items():
            _require_exact_placeholders(text, set(), location)

    def render(self, row: TrainRow) -> str:
        parts: list[str] = []
        if row.hints:
            items = [substitute(self.hint_item, {HINT_PLACEHOLDER: hint}).strip() for hint in row.hints]
            parts.append("\n".join([self.hints_header.strip(), *items]))
        if row.steps:
            parts.append(substitute(self.steps_block, {STEPS_PLACEHOLDER: self.steps_separator.join(row.steps)}).strip())
        guidance = self.skill_guidance.get(row.skill, "").strip()
        if guidance:
            parts.append(guidance)
        parts.append(self.closing.strip())
        return "\n\n".join(parts)


@dataclass(frozen=True)
class Candidate:
    row_id: str
    skill: str
    pass_name: str
    use_hints: bool
    sample_index: int
    completion: str
    code_key: str


@dataclass(frozen=True)
class Review:
    reason: str | None
    candidate: Candidate | None = None


@dataclass
class PassOutcome:
    spec: GenerationPass
    row_ids: tuple[str, ...]
    generated_samples: Counter[str] = field(default_factory=Counter)
    accepted_samples: Counter[str] = field(default_factory=Counter)
    rejections: Counter[tuple[str, str]] = field(default_factory=Counter)
    candidates: list[Candidate] = field(default_factory=list)


@dataclass(frozen=True)
class SftBuildSummary:
    export_path: Path
    summary_path: Path
    examples: int
    coverage: pd.DataFrame
    fallback_skills: tuple[str, ...]
    rejections: dict[str, int]


def load_sft_config(path: Path) -> SftDataConfig:
    return build_dataclass(SftDataConfig, load_yaml_mapping(path))


def load_hint_prompt(path: Path) -> HintPrompt:
    return build_dataclass(HintPrompt, load_yaml_mapping(path))


def normalize_statement(statement: str) -> str:
    return " ".join(statement.lower().split())


def require_no_val_overlap(ids: Iterable[str], statements: Iterable[str], val: pd.DataFrame) -> None:
    val_ids = set(val["id"].astype(str))
    val_statements = {normalize_statement(text) for text in val["statement"].astype(str)}
    shared_ids = sorted(set(ids) & val_ids)
    if shared_ids:
        raise SftDataError(f"{len(shared_ids)} SFT ids are in the validation split, e.g. '{shared_ids[0]}'")
    shared_texts = sorted({normalize_statement(text) for text in statements} & val_statements)
    if shared_texts:
        raise SftDataError(f"{len(shared_texts)} SFT statements also appear in the validation split, e.g. {shared_texts[0]!r}")


def load_train_rows(project: ProjectConfig, rows_per_skill: int | None = None) -> tuple[list[TrainRow], pd.DataFrame]:
    if rows_per_skill is not None and rows_per_skill < 1:
        raise ConfigError(f"rows_per_skill must be >= 1, got {rows_per_skill}")
    train, val = apply_split(read_text_csv(project.paths.train_csv), load_split(project.paths.split_file))
    require_columns(train, TRAIN_COLUMNS, "Train split")
    if rows_per_skill is not None:
        train = train.groupby("skill", sort=False).head(rows_per_skill).reset_index(drop=True)
    require_no_val_overlap(train["id"].astype(str), train["statement"].astype(str), val)
    rows = [
        TrainRow(
            id=str(row["id"]),
            skill=str(row["skill"]),
            skill_title=str(row["skill_title"]),
            statement=str(row["statement"]),
            answer=str(row["answer"]),
            hints=_parse_text_list(str(row["hints"]), "hints", str(row["id"])),
            steps=_parse_text_list(str(row["steps"]), "steps", str(row["id"])),
        )
        for row in train.to_dict("records")
    ]
    return rows, val


def build_sft_dataset(
    project: ProjectConfig,
    sft: SftDataConfig,
    template: PromptTemplate,
    hint_prompt: HintPrompt,
    model_id: str,
    backend_factory: Callable[[], GeneratorBackend] | None,
    *,
    rows_per_skill: int | None = None,
) -> SftBuildSummary:
    if template.tool_use is None:
        raise ConfigError(f"SFT data needs a tool-use prompt; '{template.name}' has no tool_use section")
    rows, val = load_train_rows(project, rows_per_skill)
    _require_known_skills(sft, {row.skill for row in rows})
    backend = None if backend_factory is None else backend_factory()
    accepted: dict[str, list[Candidate]] = {row.id: [] for row in rows}
    outcomes: list[PassOutcome] = []
    for spec in sft.passes:
        planned = plan_pass_rows(rows, spec, accepted, sft)
        logger.info("pass=%s planned_rows=%d use_hints=%s", spec.name, len(planned), spec.use_hints)
        if not planned:
            outcomes.append(PassOutcome(spec, ()))
            continue
        records = _pass_records(project, sft, template, hint_prompt, model_id, spec, planned, backend)
        outcome = review_pass(spec, planned, records, project.sandbox, template.answer_marker, sft.filters)
        for candidate in outcome.candidates:
            accepted[candidate.row_id].append(candidate)
        outcomes.append(outcome)
        logger.info("pass=%s per-skill results:\n%s", spec.name, pass_table(outcome, rows).to_string(index=False))
    selected = select_examples(rows, accepted, set(sft.weak_skills), sft.balance)
    coverage = coverage_table(rows, accepted, selected, sft)
    examples = export_examples(sft.export_path, rows, selected, template, val, sft.seed)
    fallback = tuple(
        str(row["skill"])
        for row in coverage.to_dict("records")
        if row["weak"] and row[f"{FINAL_COLUMNS_PREFIX}_coverage"] < sft.coverage_threshold
    )
    rejections = _rejection_totals(outcomes)
    _write_summary(sft, model_id, coverage, outcomes, examples, fallback, rejections)
    return SftBuildSummary(sft.export_path, sft.summary_path, examples, coverage, fallback, rejections)


def plan_pass_rows(
    rows: Sequence[TrainRow],
    spec: GenerationPass,
    accepted: Mapping[str, Sequence[Candidate]],
    sft: SftDataConfig,
) -> list[TrainRow]:
    weak = set(sft.weak_skills)
    planned = []
    for row in rows:
        is_weak = row.skill in weak
        if spec.scope == WEAK_SCOPE and not is_weak:
            continue
        target = sft.balance.weak_max_distinct if is_weak else sft.balance.strong_per_row
        if len(_distinct(accepted.get(row.id, ()))) < target:
            planned.append(row)
    return planned


def pass_messages(
    template: PromptTemplate,
    hint_prompt: HintPrompt,
    row: TrainRow,
    use_hints: bool,
) -> list[ChatMessage]:
    messages = render_problem_messages(template, row.problem, None)
    if not use_hints:
        return messages
    last = messages[-1]
    if last["role"] != USER_ROLE:
        raise SftDataError(f"Prompt '{template.name}' must end with a user message")
    return [*messages[:-1], {"role": USER_ROLE, "content": f"{last['content']}\n\n{hint_prompt.render(row)}"}]


def pass_prompt_name(template: PromptTemplate, hint_prompt: HintPrompt, spec: GenerationPass) -> str:
    return f"{template.name}{HINT_PROMPT_SEPARATOR}{hint_prompt.name}" if spec.use_hints else template.name


def review_pass(
    spec: GenerationPass,
    planned: Sequence[TrainRow],
    records: Mapping[str, RunRecord],
    sandbox: SandboxSettings,
    marker: str,
    filters: FilterSettings,
) -> PassOutcome:
    outcome = PassOutcome(spec, tuple(row.id for row in planned))
    flat = [(row, index, text, stats) for row in planned for index, (text, stats) in enumerate(_samples(records[row.id]))]
    results = solve_batch_with_tool([text for _, _, text, _ in flat], sandbox) if flat else []
    for (row, index, text, stats), result in zip(flat, results):
        review = review_completion(row, spec, index, text, stats, result, marker=marker, filters=filters)
        outcome.generated_samples[row.skill] += 1
        if review.candidate is None:
            outcome.rejections[(row.skill, str(review.reason))] += 1
            continue
        outcome.accepted_samples[row.skill] += 1
        outcome.candidates.append(review.candidate)
    return outcome


def review_completion(
    row: TrainRow,
    spec: GenerationPass,
    sample_index: int,
    text: str,
    stats: CompletionStats,
    result: ToolExecutionResult,
    *,
    marker: str,
    filters: FilterSettings,
) -> Review:
    if stats.finish_reason is FinishReason.LENGTH:
        return Review(REASON_TRUNCATED)
    if is_garbage(assess_completion(CompletionCheck(text, stats.finish_reason, stats.invalid_tokens))):
        return Review(REASON_GARBAGE)
    if result.status is not ExecutionStatus.OK or result.answer is None:
        return Review(f"{SANDBOX_REASON_PREFIX}{result.status.value}")
    if not is_exact_match(result.answer, row.answer):
        return Review(REASON_WRONG)
    code = extract_python_code(text)
    if code is None or is_literal_answer(code, row.statement):
        return Review(REASON_LITERAL)
    if row.skill in filters.half_up_skills and half_up_violation(code) is not None:
        return Review(REASON_ROUNDING)
    if leaked_phrase(text, filters.leak_phrases) is not None:
        return Review(REASON_LEAK)
    canonical = canonicalize_completion(text, result.answer, marker)
    if canonical is None:
        return Review(REASON_MARKER)
    candidate = Candidate(row.id, row.skill, spec.name, spec.use_hints, sample_index, canonical, code_key(code))
    return Review(None, candidate)


def select_examples(
    rows: Sequence[TrainRow],
    accepted: Mapping[str, Sequence[Candidate]],
    weak_skills: set[str],
    balance: BalanceSettings,
) -> list[Candidate]:
    selected: list[Candidate] = []
    for row in rows:
        distinct = _distinct(accepted.get(row.id, ()))
        if not distinct:
            continue
        if row.skill not in weak_skills:
            selected.extend(distinct[: balance.strong_per_row])
            continue
        chosen = distinct[: balance.weak_max_distinct]
        copies = max(len(chosen), balance.weak_min_copies)
        selected.extend(chosen[index % len(chosen)] for index in range(copies))
    return selected


def coverage_table(
    rows: Sequence[TrainRow],
    accepted: Mapping[str, Sequence[Candidate]],
    selected: Sequence[Candidate],
    sft: SftDataConfig,
) -> pd.DataFrame:
    weak = set(sft.weak_skills)
    exported = Counter(candidate.skill for candidate in selected)
    table = []
    for skill in sorted({row.skill for row in rows}):
        skill_rows = [row for row in rows if row.skill == skill]
        entry: dict[str, Any] = {"skill": skill, "weak": skill in weak, "rows": len(skill_rows)}
        for prefix, include_hints in ((SELF_COLUMNS_PREFIX, False), (FINAL_COLUMNS_PREFIX, True)):
            pools = [
                [item for item in accepted.get(row.id, ()) if include_hints or not item.use_hints] for row in skill_rows
            ]
            solved = sum(bool(pool) for pool in pools)
            entry[f"{prefix}_solved"] = solved
            entry[f"{prefix}_coverage"] = round(solved / len(skill_rows), 3)
            entry[f"{prefix}_samples"] = sum(len(pool) for pool in pools)
            entry[f"{prefix}_distinct"] = sum(len(_distinct(pool)) for pool in pools)
        entry["exported"] = exported.get(skill, 0)
        entry["fallback_needed"] = skill in weak and entry[f"{FINAL_COLUMNS_PREFIX}_coverage"] < sft.coverage_threshold
        table.append(entry)
    return pd.DataFrame(table)


def pass_table(outcome: PassOutcome, rows: Sequence[TrainRow]) -> pd.DataFrame:
    planned_ids = set(outcome.row_ids)
    planned = Counter(row.skill for row in rows if row.id in planned_ids)
    solved = Counter(skill for skill, _ in {(item.skill, item.row_id) for item in outcome.candidates})
    reasons: dict[str, Counter[str]] = {}
    for (skill, reason), count in outcome.rejections.items():
        reasons.setdefault(skill, Counter())[reason] += count
    table = []
    for skill in sorted(planned):
        generated = outcome.generated_samples[skill]
        table.append(
            {
                "skill": skill,
                "rows": planned[skill],
                "rows_solved": solved[skill],
                "samples": generated,
                "accepted": outcome.accepted_samples[skill],
                "sample_pass_rate": round(outcome.accepted_samples[skill] / generated, 3) if generated else 0.0,
                "top_rejections": ", ".join(f"{reason}={count}" for reason, count in reasons.get(skill, Counter()).most_common(3)),
            }
        )
    return pd.DataFrame(table)


def export_examples(
    path: Path,
    rows: Sequence[TrainRow],
    selected: Sequence[Candidate],
    template: PromptTemplate,
    val: pd.DataFrame,
    seed: int,
) -> int:
    if not selected:
        raise SftDataError("No verified completions to export; check the pass tables and rejection reasons")
    by_id = {row.id: row for row in rows}
    payloads = [_export_payload(by_id[candidate.row_id], candidate, template) for candidate in selected]
    require_no_val_overlap(
        (payload["id"] for payload in payloads),
        (payload["statement"] for payload in payloads),
        val,
    )
    random.Random(seed).shuffle(payloads)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text("".join(json.dumps(payload, ensure_ascii=False) + "\n" for payload in payloads), encoding="utf-8")
    os.replace(temporary, path)
    return len(payloads)


def _export_payload(row: TrainRow, candidate: Candidate, template: PromptTemplate) -> dict[str, Any]:
    messages = render_problem_messages(template, row.problem, None)
    return {
        "id": row.id,
        "skill": row.skill,
        "skill_title": row.skill_title,
        "statement": row.statement,
        "answer": row.answer,
        "prompt": template.name,
        "source_pass": candidate.pass_name,
        "sample_index": candidate.sample_index,
        "messages": [*messages, {"role": ASSISTANT_ROLE, "content": candidate.completion}],
    }


def _pass_records(
    project: ProjectConfig,
    sft: SftDataConfig,
    template: PromptTemplate,
    hint_prompt: HintPrompt,
    model_id: str,
    spec: GenerationPass,
    planned: Sequence[TrainRow],
    backend: GeneratorBackend | None,
) -> dict[str, RunRecord]:
    path = sft.pass_path(spec)
    prompt_name = pass_prompt_name(template, hint_prompt, spec)
    if backend is not None:
        messages = {row.id: pass_messages(template, hint_prompt, row, spec.use_hints) for row in planned}
        settings = RunSettings(
            split=TRAIN_SPLIT,
            prompt_name=prompt_name,
            sampling=SamplingConfig(
                max_new_tokens=sft.max_new_tokens,
                temperature=spec.temperature,
                top_p=project.inference.top_p,
                top_k=project.inference.top_k,
                num_samples=spec.num_samples,
            ),
            batch_size=spec.batch_size,
            seed=sft.pass_seed(spec),
        )
        run_generation([row.problem for row in planned], messages, backend, settings, path)
    return _completed_records(path, planned, prompt_name, model_id, spec)


def _completed_records(
    path: Path,
    planned: Sequence[TrainRow],
    prompt_name: str,
    model_id: str,
    spec: GenerationPass,
) -> dict[str, RunRecord]:
    records_file = read_records(path)
    records = {record.id: record for record in records_file.records}
    missing = [row.id for row in planned if row.id not in records]
    if missing:
        raise SftDataError(
            f"Pass '{spec.name}' is missing {len(missing)} of {len(planned)} planned rows in {path} "
            f"(e.g. '{missing[0]}'); run the build without --export-only to generate them"
        )
    chosen = [records[row.id] for row in planned]
    require_consistent_signature(chosen)
    first = chosen[0]
    if first.prompt_name != prompt_name or first.model_id != model_id or first.split != TRAIN_SPLIT:
        raise SftDataError(
            f"{path} was generated with prompt='{first.prompt_name}' model='{first.model_id}' split='{first.split}', "
            f"expected prompt='{prompt_name}' model='{model_id}' split='{TRAIN_SPLIT}'"
        )
    if any(len(record.completions) != spec.num_samples for record in chosen):
        raise SftDataError(f"{path} has records without {spec.num_samples} completions; use a new dataset name")
    return {record.id: record for record in chosen}


def _samples(record: RunRecord) -> list[tuple[str, CompletionStats]]:
    return list(zip(record.completions, record.completion_stats))


def _distinct(candidates: Iterable[Candidate]) -> list[Candidate]:
    seen: set[str] = set()
    unique: list[Candidate] = []
    for candidate in candidates:
        if candidate.code_key not in seen:
            seen.add(candidate.code_key)
            unique.append(candidate)
    return unique


def _rejection_totals(outcomes: Sequence[PassOutcome]) -> dict[str, int]:
    totals: Counter[str] = Counter()
    for outcome in outcomes:
        for (_, reason), count in outcome.rejections.items():
            totals[reason] += count
    return dict(totals.most_common())


def _write_summary(
    sft: SftDataConfig,
    model_id: str,
    coverage: pd.DataFrame,
    outcomes: Sequence[PassOutcome],
    examples: int,
    fallback: Sequence[str],
    rejections: Mapping[str, int],
) -> None:
    payload = {
        "name": sft.name,
        "model_id": model_id,
        "examples": examples,
        "coverage_threshold": sft.coverage_threshold,
        "fallback_needed": list(fallback),
        "rejections": dict(rejections),
        "passes": [
            {
                "name": outcome.spec.name,
                "use_hints": outcome.spec.use_hints,
                "rows": len(outcome.row_ids),
                "samples": sum(outcome.generated_samples.values()),
                "accepted": sum(outcome.accepted_samples.values()),
            }
            for outcome in outcomes
        ],
        "coverage": [{key: _json_value(value) for key, value in row.items()} for row in coverage.to_dict("records")],
    }
    sft.summary_path.parent.mkdir(parents=True, exist_ok=True)
    sft.summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _json_value(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _require_known_skills(sft: SftDataConfig, skills: set[str]) -> None:
    unknown = sorted((set(sft.weak_skills) | set(sft.filters.half_up_skills)) - skills)
    if unknown:
        raise ConfigError(f"weak_skills/half_up_skills name skills that are not in the train rows: {unknown}")


def _parse_text_list(raw: str, column: str, row_id: str) -> tuple[str, ...]:
    if not raw.strip():
        return ()
    try:
        values = json.loads(raw)
    except json.JSONDecodeError as error:
        raise SftDataError(f"Row '{row_id}': {column} is not valid JSON: {raw[:50]!r}") from error
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise SftDataError(f"Row '{row_id}': {column} must be a JSON list of strings")
    return tuple(value.strip() for value in values if value.strip())


def _require_exact_placeholders(text: str, expected: set[str], location: str) -> None:
    found = placeholders(text)
    if found != expected:
        raise ConfigError(f"hint prompt '{location}' must use placeholders {sorted(expected)}, found {sorted(found)}")
