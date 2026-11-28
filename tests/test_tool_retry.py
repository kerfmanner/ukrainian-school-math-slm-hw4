from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import REPO_ROOT, MiniProject
from math_solver.generation import MockBackend, SamplingConfig
from math_solver.inference import (
    Problem,
    RunSettings,
    RunSummary,
    load_problems,
    render_problem_messages,
    run_generation,
)
from math_solver.prompts import ChatMessage, load_prompt
from math_solver.run_records import RunRecord, RunRecordError, read_records
from math_solver.scoring import TOOL_METHOD, scoring_options, score_records
from math_solver.structured import ConfigError
from math_solver.tool_retry import NO_OUTPUT_DETAIL, build_tool_retry_policy, first_attempt_records

MODEL_ID = "google/gemma-3-4b-it"
PROMPT = "tool_use_python"
GREEDY = SamplingConfig(max_new_tokens=64, temperature=0.0, top_p=1.0, top_k=0, num_samples=1)
SAMPLED = SamplingConfig(max_new_tokens=64, temperature=0.7, top_p=1.0, top_k=0, num_samples=3)
FEEDBACK_HEADER = "Під час виконання коду сталася помилка"
FAILING_SKILL = "A-ADD"
SYNTAX_SKILL = "B-MUL"
OK_SKILL = "C-FRAC"
FAILING_CODE = "Рахую.\n```python\nanswer = total + 1\n```\nВідповідь: 1"
SYNTAX_CODE = "Рахую.\n```python\nx = 1\n    answer = x + 1\n```\nВідповідь: 2"
NO_OUTPUT_CODE = "Рахую.\n```python\nresult = 3 * 4\n```\nВідповідь: 12"
BLOCKED_IMPORT_CODE = "Рахую.\n```python\nimport os\nanswer = 2\n```\nВідповідь: 2"
TIMEOUT_CODE = "Рахую.\n```python\nwhile True:\n    pass\n```\nВідповідь: 3"
FIXED_CODE = "Виправлено.\n```python\nanswer = 77\n```\nВідповідь: 77"
OK_CODE = "Рахую.\n```python\nanswer = 5\n```\nВідповідь: 5"
RUN_INFERENCE = REPO_ROOT / "scripts" / "run_inference.py"


class ScriptedResponder:
    def __init__(self, first_turn: dict[str, str] | None = None) -> None:
        self.prompts: list[str] = []
        self.first_turn = first_turn or {FAILING_SKILL: FAILING_CODE, SYNTAX_SKILL: SYNTAX_CODE}

    def __call__(self, prompt: str, sample_index: int) -> str:
        self.prompts.append(prompt)
        if FEEDBACK_HEADER in prompt:
            return FIXED_CODE
        for skill, completion in self.first_turn.items():
            if f"Тема {skill}" in prompt:
                return completion
        return OK_CODE


def _messages(project: MiniProject) -> tuple[list[Problem], dict[str, list[ChatMessage]]]:
    config = project.config
    template = load_prompt(config.prompts.directory, PROMPT)
    problems = load_problems(config, "val")
    return problems, {problem.id: render_problem_messages(template, problem, None) for problem in problems}


def _run(
    project: MiniProject,
    output: Path,
    backend: MockBackend,
    *,
    retry: bool = True,
    sampling: SamplingConfig = GREEDY,
    batch_size: int = 4,
    timeout_seconds: float | None = None,
) -> RunSummary:
    config = project.config
    template = load_prompt(config.prompts.directory, PROMPT)
    problems, messages = _messages(project)
    settings = RunSettings(split="val", prompt_name=PROMPT, sampling=sampling, batch_size=batch_size, seed=42)
    sandbox = config.sandbox if timeout_seconds is None else replace(config.sandbox, timeout_seconds=timeout_seconds)
    policy = build_tool_retry_policy(template, sandbox) if retry else None
    return run_generation(problems, messages, backend, settings, output, policy)


def _by_skill(records: list[RunRecord], skill: str) -> list[RunRecord]:
    return [record for record in records if record.skill == skill]


def test_sandbox_exception_is_retried_once_with_traceback(mini_project: MiniProject, tmp_path: Path) -> None:
    responder = ScriptedResponder()
    output = tmp_path / "retry.jsonl"
    summary = _run(mini_project, output, MockBackend(model_id=MODEL_ID, responder=responder))
    records = read_records(output).records
    failing = _by_skill(records, FAILING_SKILL)
    syntax = _by_skill(records, SYNTAX_SKILL)
    assert failing and summary.tool_retry_statuses == {"ok": len(failing) + len(syntax)}
    for record in failing:
        retry = record.tool_retries[0] if record.tool_retries else None
        assert retry is not None
        assert record.completions == (FIXED_CODE,)
        assert retry.first_completion == FAILING_CODE
        assert (retry.first_status, retry.retry_status) == ("error", "ok")
        assert "NameError: name 'total' is not defined" in retry.error
        assert 'line 1, in <module>' in retry.error
        assert retry.error in retry.feedback and FEEDBACK_HEADER in retry.feedback
    for record in records:
        assert record.generation_params["max_tool_retries"] == 1
        assert record.generation_params["tool_retry_on"] == ["error", "no_output", "rejected"]
    assert all(record.tool_retries == (None,) for record in _by_skill(records, OK_SKILL))
    retry_prompts = [prompt for prompt in responder.prompts if FEEDBACK_HEADER in prompt]
    assert len(retry_prompts) == len(failing) + len(syntax)
    assert sum(f"<assistant>\n{FAILING_CODE}\n<user>\n{FEEDBACK_HEADER}" in prompt for prompt in retry_prompts) == len(
        failing
    )


def test_syntax_error_is_retried_with_rejection_reason(mini_project: MiniProject, tmp_path: Path) -> None:
    responder = ScriptedResponder()
    output = tmp_path / "retry.jsonl"
    _run(mini_project, output, MockBackend(model_id=MODEL_ID, responder=responder))
    syntax = _by_skill(read_records(output).records, SYNTAX_SKILL)
    assert syntax
    for record in syntax:
        retry = record.tool_retries[0] if record.tool_retries else None
        assert retry is not None
        assert (retry.first_status, retry.retry_status) == ("rejected", "ok")
        assert retry.error == "syntax error: unexpected indent (line 2)"
        assert retry.first_completion == SYNTAX_CODE and record.completions == (FIXED_CODE,)
    assert sum(f"<assistant>\n{SYNTAX_CODE}\n<user>\n{FEEDBACK_HEADER}" in prompt for prompt in responder.prompts) == len(
        syntax
    )


@pytest.mark.parametrize(
    ("first_turn", "status", "error"),
    [
        (NO_OUTPUT_CODE, "no_output", NO_OUTPUT_DETAIL),
        (BLOCKED_IMPORT_CODE, "rejected", "import of 'os' is not allowed"),
    ],
)
def test_no_output_and_blocked_imports_are_retried(
    mini_project: MiniProject, tmp_path: Path, first_turn: str, status: str, error: str
) -> None:
    output = tmp_path / "retry.jsonl"
    responder = ScriptedResponder({FAILING_SKILL: first_turn})
    _run(mini_project, output, MockBackend(model_id=MODEL_ID, responder=responder))
    retried = _by_skill(read_records(output).records, FAILING_SKILL)
    assert retried
    for record in retried:
        retry = record.tool_retries[0] if record.tool_retries else None
        assert retry is not None and (retry.first_status, retry.error) == (status, error)
        assert error in retry.feedback


def test_timeout_is_not_retried(mini_project: MiniProject, tmp_path: Path) -> None:
    output = tmp_path / "retry.jsonl"
    responder = ScriptedResponder({FAILING_SKILL: TIMEOUT_CODE})
    summary = _run(mini_project, output, MockBackend(model_id=MODEL_ID, responder=responder), timeout_seconds=0.5)
    timed_out = _by_skill(read_records(output).records, FAILING_SKILL)
    assert timed_out and summary.tool_retry_statuses == {}
    assert all(record.tool_retries == (None,) and record.completions == (TIMEOUT_CODE,) for record in timed_out)


def test_scoring_uses_the_retried_completion(mini_project: MiniProject, tmp_path: Path) -> None:
    output = tmp_path / "retry.jsonl"
    _run(mini_project, output, MockBackend(model_id=MODEL_ID, responder=ScriptedResponder()))
    records = read_records(output).records
    template = load_prompt(mini_project.config.prompts.directory, PROMPT)
    options = scoring_options(mini_project.config, template, tool_text_fallback=True)
    scored = {problem.id: problem for problem in score_records(records, options)}
    for record in _by_skill(records, FAILING_SKILL):
        assert scored[record.id].prediction == "77"
        assert scored[record.id].method == TOOL_METHOD


def test_retries_are_per_sample_and_respect_batch_size(mini_project: MiniProject, tmp_path: Path) -> None:
    backend = MockBackend(model_id=MODEL_ID, responder=ScriptedResponder())
    output = tmp_path / "sampled.jsonl"
    summary = _run(mini_project, output, backend, sampling=SAMPLED, batch_size=2)
    records = read_records(output).records
    failing = _by_skill(records, FAILING_SKILL) + _by_skill(records, SYNTAX_SKILL)
    assert summary.tool_retry_statuses == {"ok": 3 * len(failing)}
    assert all(record.completions == (FIXED_CODE,) * 3 for record in failing)
    assert max(backend.batch_sizes) <= 2


def test_first_attempt_records_restore_original_completions(mini_project: MiniProject, tmp_path: Path) -> None:
    output = tmp_path / "retry.jsonl"
    _run(mini_project, output, MockBackend(model_id=MODEL_ID, responder=ScriptedResponder()))
    retried = read_records(output).records
    single = tmp_path / "single.jsonl"
    _run(mini_project, single, MockBackend(model_id=MODEL_ID, responder=ScriptedResponder()), retry=False)
    restored = first_attempt_records(retried)
    expected = {record.id: record for record in read_records(single).records}
    for record in restored:
        assert record.tool_retries is None
        assert record.completions == expected[record.id].completions
        assert record.completion_stats == expected[record.id].completion_stats


def test_first_attempt_records_require_retry_run(mini_project: MiniProject, tmp_path: Path) -> None:
    output = tmp_path / "single.jsonl"
    _run(mini_project, output, MockBackend(model_id=MODEL_ID, responder=ScriptedResponder()), retry=False)
    with pytest.raises(RunRecordError, match="retry-on-sandbox-error"):
        first_attempt_records(read_records(output).records)


def test_default_run_has_no_retry_fields(mini_project: MiniProject, tmp_path: Path) -> None:
    output = tmp_path / "single.jsonl"
    summary = _run(mini_project, output, MockBackend(model_id=MODEL_ID, responder=ScriptedResponder()), retry=False)
    payloads = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert summary.tool_retry_statuses is None
    assert all("tool_retries" not in payload for payload in payloads)
    assert all("max_tool_retries" not in payload["generation_params"] for payload in payloads)
    failing = [payload for payload in payloads if payload["skill"] == FAILING_SKILL]
    assert all(payload["completions"] == [FAILING_CODE] for payload in failing)


def test_retry_setting_is_part_of_the_resume_signature(mini_project: MiniProject, tmp_path: Path) -> None:
    output = tmp_path / "run.jsonl"
    _run(mini_project, output, MockBackend(model_id=MODEL_ID, responder=ScriptedResponder()), retry=False)
    with pytest.raises(RunRecordError, match="max_tool_retries"):
        _run(mini_project, output, MockBackend(model_id=MODEL_ID, responder=ScriptedResponder()))


def test_retry_policy_requires_tool_prompt(mini_project: MiniProject) -> None:
    template = load_prompt(mini_project.config.prompts.directory, "baseline_cot")
    with pytest.raises(ConfigError, match="tool-use prompt"):
        build_tool_retry_policy(template, mini_project.config.sandbox)


def _cli(project: MiniProject, output: Path, *args: str) -> subprocess.CompletedProcess[str]:
    base = ("--config", str(project.config_path), "--backend", "mock", "--split", "val", "--output", str(output))
    return subprocess.run(
        [sys.executable, str(RUN_INFERENCE), *base, *args], capture_output=True, text=True, check=False
    )


def test_cli_retry_flag(mini_project: MiniProject, tmp_path: Path) -> None:
    output = tmp_path / "cli.jsonl"
    result = _cli(mini_project, output, "--prompt", PROMPT, "--retry-on-sandbox-error")
    assert result.returncode == 0, result.stderr
    assert "retry_on_sandbox_error=True" in result.stderr
    assert "tool retries: retried=0" in result.stderr
    records = read_records(output).records
    assert all(record.tool_retries == (None,) for record in records)


def test_cli_retry_flag_rejects_non_tool_prompt(mini_project: MiniProject, tmp_path: Path) -> None:
    result = _cli(mini_project, tmp_path / "cli.jsonl", "--prompt", "baseline_cot", "--retry-on-sandbox-error")
    assert result.returncode == 1
    assert "tool-use prompt" in result.stderr
    assert "Traceback" not in result.stderr


SCORE_RUN = REPO_ROOT / "scripts" / "score_run.py"


def _score(project: MiniProject, run_file: Path, report_dir: Path, *args: str) -> subprocess.CompletedProcess[str]:
    base = ("--config", str(project.config_path), "--run", str(run_file), "--report-dir", str(report_dir))
    return subprocess.run([sys.executable, str(SCORE_RUN), *base, *args], capture_output=True, text=True, check=False)


def _metrics(report_dir: Path, run_name: str) -> dict:
    return json.loads((report_dir / f"{run_name}__metrics.json").read_text(encoding="utf-8"))


def test_score_run_first_attempt_matches_single_turn_run(mini_project: MiniProject, tmp_path: Path) -> None:
    retry_file = tmp_path / "run__retry.jsonl"
    single_file = tmp_path / "run__single.jsonl"
    _run(mini_project, retry_file, MockBackend(model_id=MODEL_ID, responder=ScriptedResponder()))
    _run(mini_project, single_file, MockBackend(model_id=MODEL_ID, responder=ScriptedResponder()), retry=False)
    reports = tmp_path / "reports"
    first = _score(mini_project, retry_file, reports, "--first-attempt")
    assert first.returncode == 0, first.stderr
    assert "first-attempt scoring: restored 6 retried samples" in first.stderr
    assert _score(mini_project, retry_file, reports).returncode == 0
    assert _score(mini_project, single_file, reports).returncode == 0
    first_attempt = _metrics(reports, "run__retry__first_attempt")
    with_retry, single = _metrics(reports, "run__retry"), _metrics(reports, "run__single")
    keys = ("accuracy", "correct", "per_skill", "per_method", "tool_statuses", "health")
    assert {key: first_attempt[key] for key in keys} == {key: single[key] for key in keys}
    assert first_attempt["tool_statuses"] != with_retry["tool_statuses"]


def test_score_run_first_attempt_requires_retry_run(mini_project: MiniProject, tmp_path: Path) -> None:
    single_file = tmp_path / "single.jsonl"
    _run(mini_project, single_file, MockBackend(model_id=MODEL_ID, responder=ScriptedResponder()), retry=False)
    result = _score(mini_project, single_file, tmp_path / "reports", "--first-attempt")
    assert result.returncode == 1
    assert "retry-on-sandbox-error" in result.stderr and "Traceback" not in result.stderr
