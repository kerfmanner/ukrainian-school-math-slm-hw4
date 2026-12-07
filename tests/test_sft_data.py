from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from conftest import REPO_ROOT, MiniProject
from math_solver.generation import FinishReason, MockBackend
from math_solver.inference import Problem, render_problem_messages
from math_solver.prompts import load_prompt
from math_solver.run_records import CompletionStats
from math_solver.sft_data import (
    REASON_GARBAGE,
    REASON_LEAK,
    REASON_LITERAL,
    REASON_MARKER,
    REASON_ROUNDING,
    REASON_TRUNCATED,
    REASON_WRONG,
    Candidate,
    GenerationPass,
    SftDataConfig,
    SftDataError,
    TrainRow,
    build_sft_dataset,
    coverage_table,
    load_hint_prompt,
    load_sft_config,
    load_train_rows,
    require_no_val_overlap,
    review_completion,
    select_examples,
)
from math_solver.sft_filters import leaked_phrase
from math_solver.structured import ConfigError
from math_solver.tool_use import ExecutionStatus, ToolExecutionResult

MODEL_ID = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"
PROMPT = "tool_use_python"
HINT_PROMPT_PATH = REPO_ROOT / "prompts" / "hints" / "tool_use_python_hints.yaml"
HINT_HEADER = "Підказки вчителя"
STRONG_SKILL = "A-ADD"
WEAK_SKILL = "B-MUL"
HALF_UP_SKILL = "C-FRAC"
STATEMENT_PATTERN = re.compile(r"Задача: (.+)")
OK = CompletionStats(10, FinishReason.STOP)


def _code(body: str, marker_value: str = "999") -> str:
    return f"Рахую.\n```python\n{body}\n```\nВідповідь: {marker_value}"


class ScriptedSolver:
    def __init__(self, gold: dict[str, str]) -> None:
        self.gold = gold
        self.sampled = False
        self.calls: list[tuple[str, int]] = []

    def __call__(self, prompt: str, sample_index: int) -> str:
        statement = STATEMENT_PATTERN.search(prompt).group(1).strip()
        self.calls.append((statement, sample_index))
        value = int(self.gold[statement])
        hinted = HINT_HEADER in prompt
        if f"Тема {STRONG_SKILL}" in prompt:
            return _code(f"answer = {value - 1} + 1")
        if f"Тема {WEAK_SKILL}" in prompt:
            return self._weak(value, hinted, sample_index)
        return self._half_up(value, hinted, sample_index)

    def _weak(self, value: int, hinted: bool, sample_index: int) -> str:
        if hinted:
            leaked = "За підказкою множимо.\n" + _code(f"answer = {value - 3} + 3")
            return [leaked, _code(f"answer = {value - 4} + 4")][sample_index]
        if not self.sampled:
            return _code(f"answer = {value} + 1")
        return [_code(f"answer = {value}"), _code(f"answer = {value - 2} + 2"), _code(f"answer = {value - 2}  +  2")][
            sample_index
        ]

    def _half_up(self, value: int, hinted: bool, sample_index: int) -> str:
        if hinted:
            return _code(f"answer = {value}")
        if not self.sampled:
            return _code(f"answer = {value} // 1")
        return [
            _code(f"answer = round({value}.0)"),
            _code(f"answer = (({value} + 0) // 1) * 1"),
            _code(f"answer = (({value} + 0) // 1) * 1"),
        ][sample_index]


class SamplingAwareBackend(MockBackend):
    def generate(self, prompts, sampling, seed):
        self.responder.sampled = sampling.num_samples > 1
        return super().generate(prompts, sampling, seed)


def _with_hints(project: MiniProject) -> pd.DataFrame:
    train = project.train.copy()
    train["hints"] = [json.dumps([f"Подумай про {row}"], ensure_ascii=False) for row in train["id"]]
    train.to_csv(project.config.paths.train_csv, index=False)
    return train


def _sft_config(project: MiniProject, **overrides: object) -> SftDataConfig:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "sft_data.yaml").read_text(encoding="utf-8"))
    raw.update(
        output_dir=str(project.root / "outputs" / "sft"),
        hint_prompt=str(HINT_PROMPT_PATH),
        weak_skills=[WEAK_SKILL, HALF_UP_SKILL],
        passes=[
            {"name": "self_greedy", "use_hints": False, "scope": "all", "num_samples": 1, "temperature": 0.0, "batch_size": 2},
            {"name": "self_sampled", "use_hints": False, "scope": "weak", "num_samples": 3, "temperature": 0.7, "batch_size": 2},
            {"name": "hints", "use_hints": True, "scope": "all", "num_samples": 2, "temperature": 0.7, "batch_size": 2},
        ],
        filters={"leak_phrases": ["підказк"], "half_up_skills": [HALF_UP_SKILL]},
    )
    raw.update(overrides)
    path = project.root / "sft.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return load_sft_config(path)


def _build(project: MiniProject, sft: SftDataConfig, backend: MockBackend | None):
    config = project.config
    template = load_prompt(config.prompts.directory, PROMPT)
    factory = None if backend is None else (lambda: backend)
    return build_sft_dataset(config, sft, template, load_hint_prompt(sft.hint_prompt), MODEL_ID, factory)


def _backend(project: MiniProject) -> tuple[SamplingAwareBackend, ScriptedSolver]:
    solver = ScriptedSolver(project.gold_by_statement())
    return SamplingAwareBackend(model_id=MODEL_ID, responder=solver), solver


def _exported(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_repo_configs_load() -> None:
    sft = load_sft_config(REPO_ROOT / "configs" / "sft_data.yaml")
    assert [spec.name for spec in sft.passes] == ["self_greedy", "self_sampled", "hints"]
    assert set(sft.weak_skills) == {"N-ROUND", "F-REDUCE", "F-MIXED", "U-MASS", "N-GCD", "D-MUL10"}
    assert sft.filters.half_up_skills == ("N-ROUND",)
    assert load_hint_prompt(REPO_ROOT / sft.hint_prompt).skill_guidance["N-ROUND"]


def test_pass_list_must_be_a_list_of_mappings(mini_project: MiniProject) -> None:
    with pytest.raises(ConfigError, match="passes"):
        _sft_config(mini_project, passes={"name": "x"})
    with pytest.raises(ConfigError, match="temperature"):
        GenerationPass("bad", False, "all", 3, 0.0, 2)


def test_hint_prompt_adds_round_half_up_guidance_only_for_n_round() -> None:
    prompt = load_hint_prompt(HINT_PROMPT_PATH)
    row = TrainRow("1", "N-ROUND", "Округлення", "Округли 465501 до тисяч.", "466000", ("Подивись на сотні.",), ())
    text = prompt.render(row)
    assert "- Подивись на сотні." in text
    assert "ROUND_HALF_UP" in text and "((n + p // 2) // p) * p" in text
    assert "Проміжні значення" not in text
    other = prompt.render(TrainRow("2", "F-MIXED", "Дроби", "25/2", "1/2", ("Поділи з остачею.",), ("12",)))
    assert "ROUND_HALF_UP" not in other
    assert "Проміжні значення з розв'язку вчителя: 12" in other


@pytest.mark.parametrize("text", ["Як сказано в підказці, ділимо.", "За підказкою вчителя множимо.", "Підказано, що треба поділити."])
def test_repo_leak_phrases_cover_ukrainian_inflections(text: str) -> None:
    sft = load_sft_config(REPO_ROOT / "configs" / "sft_data.yaml")
    assert leaked_phrase(text, sft.filters.leak_phrases) is not None


def test_val_overlap_is_a_hard_error() -> None:
    val = pd.DataFrame({"id": ["v1"], "statement": ["Обчисли  287 : 10."]})
    with pytest.raises(SftDataError, match="ids are in the validation split"):
        require_no_val_overlap(["t1", "v1"], ["a", "b"], val)
    with pytest.raises(SftDataError, match="statements also appear"):
        require_no_val_overlap(["t1"], ["обчисли 287 : 10."], val)
    require_no_val_overlap(["t1"], ["Обчисли 288 : 10."], val)


def test_train_rows_sharing_a_val_statement_abort_the_build(mini_project: MiniProject) -> None:
    config = mini_project.config
    train = mini_project.train.copy()
    rows, val = load_train_rows(config)
    train.loc[train["id"] == rows[0].id, "statement"] = str(val["statement"].iloc[0])
    train.to_csv(config.paths.train_csv, index=False)
    with pytest.raises(SftDataError, match="validation split"):
        load_train_rows(config)


def test_train_rows_exclude_validation_ids(mini_project: MiniProject) -> None:
    rows, val = load_train_rows(mini_project.config)
    assert rows and not {row.id for row in rows} & set(val["id"])
    assert len(load_train_rows(mini_project.config, rows_per_skill=1)[0]) == 3


@pytest.mark.parametrize(
    ("text", "stats", "result", "reason"),
    [
        (_code("answer = 2 + 3"), CompletionStats(10, FinishReason.LENGTH), ToolExecutionResult(ExecutionStatus.OK, "5"), REASON_TRUNCATED),
        ("", OK, ToolExecutionResult(ExecutionStatus.NO_CODE, None), REASON_GARBAGE),
        (_code("answer = x"), OK, ToolExecutionResult(ExecutionStatus.ERROR, None, error="NameError"), "sandbox_error"),
        (_code("answer = 2 + 2"), OK, ToolExecutionResult(ExecutionStatus.OK, "4"), REASON_WRONG),
        (_code("answer = 5"), OK, ToolExecutionResult(ExecutionStatus.OK, "5"), REASON_LITERAL),
        (_code("answer = round(4.6) + 0"), OK, ToolExecutionResult(ExecutionStatus.OK, "5"), REASON_ROUNDING),
        ("Підказка каже додати.\n" + _code("answer = 2 + 3"), OK, ToolExecutionResult(ExecutionStatus.OK, "5"), REASON_LEAK),
        ("Відповідь: 5\n" + _code("answer = 2 + 3"), OK, ToolExecutionResult(ExecutionStatus.OK, "5"), REASON_MARKER),
    ],
)
def test_review_rejections(text: str, stats: CompletionStats, result: ToolExecutionResult, reason: str) -> None:
    sft = load_sft_config(REPO_ROOT / "configs" / "sft_data.yaml")
    row = TrainRow("1", "N-ROUND", "Тема", "Обчисли 2 і 3.", "5", (), ())
    spec = sft.passes[0]
    review = review_completion(row, spec, 0, text, stats, result, marker="Відповідь:", filters=sft.filters)
    assert review.reason == reason and review.candidate is None


def test_review_accepts_and_canonicalizes() -> None:
    sft = load_sft_config(REPO_ROOT / "configs" / "sft_data.yaml")
    row = TrainRow("1", "N-GCD", "Тема", "Обчисли 2 і 3.", "5", (), ())
    review = review_completion(
        row,
        sft.passes[0],
        0,
        _code("answer = 2 + 3", marker_value="6") + "\nЦе все.",
        OK,
        ToolExecutionResult(ExecutionStatus.OK, "5"),
        marker="Відповідь:",
        filters=sft.filters,
    )
    assert review.reason is None and review.candidate is not None
    assert review.candidate.completion.endswith("```\n\nВідповідь: 5")


def test_balancing_upsamples_weak_rows_and_caps_distinct() -> None:
    sft = load_sft_config(REPO_ROOT / "configs" / "sft_data.yaml")
    rows = [
        TrainRow("s", "AVG", "", "", "1", (), ()),
        TrainRow("w1", "N-GCD", "", "", "1", (), ()),
        TrainRow("w2", "N-GCD", "", "", "1", (), ()),
    ]

    def candidate(row_id: str, key: str, use_hints: bool = False) -> Candidate:
        skill = "AVG" if row_id == "s" else "N-GCD"
        return Candidate(row_id, skill, "hints" if use_hints else "self", use_hints, 0, key, key)

    accepted = {
        "s": [candidate("s", "a"), candidate("s", "b")],
        "w1": [candidate("w1", "x", True)],
        "w2": [candidate("w2", k) for k in ("p", "q", "q", "r", "t")],
    }
    selected = select_examples(rows, accepted, set(sft.weak_skills), sft.balance)
    assert [(item.row_id, item.code_key) for item in selected] == [
        ("s", "a"),
        ("w1", "x"),
        ("w1", "x"),
        ("w2", "p"),
        ("w2", "q"),
        ("w2", "r"),
    ]
    table = coverage_table(rows, accepted, selected, sft).set_index("skill")
    assert table.loc["N-GCD", "self_solved"] == 1 and table.loc["N-GCD", "final_solved"] == 2
    assert table.loc["N-GCD", "final_distinct"] == 5 and table.loc["N-GCD", "exported"] == 5
    assert not table.loc["N-GCD", "fallback_needed"]
    assert table.loc["N-GCD", "self_coverage"] == 0.5


def test_build_filters_balances_and_exports(mini_project: MiniProject) -> None:
    _with_hints(mini_project)
    sft = _sft_config(mini_project)
    backend, solver = _backend(mini_project)
    summary = _build(mini_project, sft, backend)

    rows, val = load_train_rows(mini_project.config)
    train_ids = {row.id for row in rows}
    exported = _exported(summary.export_path)
    by_skill: dict[str, list[dict]] = {}
    for item in exported:
        by_skill.setdefault(item["skill"], []).append(item)
    assert {skill: len(items) for skill, items in by_skill.items()} == {STRONG_SKILL: 3, WEAK_SKILL: 6, HALF_UP_SKILL: 6}
    assert summary.examples == 15 and summary.fallback_skills == ()
    assert {item["id"] for item in exported} <= train_ids
    assert not {item["id"] for item in exported} & set(val["id"])
    assert {item["source_pass"] for item in by_skill[STRONG_SKILL]} == {"self_greedy"}
    assert {item["source_pass"] for item in by_skill[WEAK_SKILL]} == {"self_sampled", "hints"}
    assert {item["source_pass"] for item in by_skill[HALF_UP_SKILL]} == {"self_sampled"}

    template = load_prompt(mini_project.config.prompts.directory, PROMPT)
    gold = mini_project.gold_by_statement()
    for item in exported:
        problem_messages = item["messages"][:-1]
        reply = item["messages"][-1]["content"]
        assert reply.endswith(f"Відповідь: {gold[item['statement']]}")
        assert "999" not in reply and "підказ" not in reply.lower()
        assert HINT_HEADER not in json.dumps(problem_messages, ensure_ascii=False)
        assert problem_messages == render_problem_messages(template, _problem(item), None)

    assert summary.rejections[REASON_WRONG] == 3
    assert summary.rejections[REASON_LITERAL] == 3 + 6
    assert summary.rejections[REASON_ROUNDING] == 3 + 3
    assert summary.rejections[REASON_LEAK] == 3
    report = json.loads(summary.summary_path.read_text(encoding="utf-8"))
    assert [item["rows"] for item in report["passes"]] == [9, 6, 6]
    coverage = summary.coverage.set_index("skill")
    assert coverage.loc[WEAK_SKILL, "self_coverage"] == 1.0 and coverage.loc[WEAK_SKILL, "final_distinct"] == 6


def test_build_resumes_without_generating_and_exports_offline(mini_project: MiniProject) -> None:
    _with_hints(mini_project)
    sft = _sft_config(mini_project)
    backend, _ = _backend(mini_project)
    first = _build(mini_project, sft, backend)
    first_export = first.export_path.read_text(encoding="utf-8")

    resumed_backend, resumed_solver = _backend(mini_project)
    resumed = _build(mini_project, sft, resumed_backend)
    assert resumed_backend.batch_sizes == [] and resumed_solver.calls == []
    assert resumed.export_path.read_text(encoding="utf-8") == first_export

    offline = _build(mini_project, sft, None)
    assert offline.export_path.read_text(encoding="utf-8") == first_export


def test_export_only_needs_finished_passes(mini_project: MiniProject) -> None:
    _with_hints(mini_project)
    with pytest.raises(SftDataError, match="missing"):
        _build(mini_project, _sft_config(mini_project), None)


def test_unknown_weak_skill_is_rejected(mini_project: MiniProject) -> None:
    sft = _sft_config(mini_project, weak_skills=["N-ROUND"])
    backend, _ = _backend(mini_project)
    with pytest.raises(ConfigError, match="not in the train rows"):
        _build(mini_project, sft, backend)


def _problem(item: dict) -> Problem:
    return Problem(id=item["id"], skill=item["skill"], skill_title=item["skill_title"], statement=item["statement"])
