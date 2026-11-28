from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from math_solver.generation import Generation, GenerationError, GeneratorBackend, SamplingConfig, derive_batch_seed
from math_solver.prompts import ASSISTANT_ROLE, USER_ROLE, ChatMessage, PromptTemplate
from math_solver.run_records import CompletionStats, RunRecord, RunRecordError, ToolRetry
from math_solver.structured import ConfigError
from math_solver.tool_use import ExecutionStatus, SandboxSettings, solve_with_tool

MAX_TOOL_RETRIES = 1
RETRY_SEED_PREFIX = "retry"
RETRY_STATUSES: tuple[ExecutionStatus, ...] = (
    ExecutionStatus.ERROR,
    ExecutionStatus.NO_OUTPUT,
    ExecutionStatus.REJECTED,
)
NO_OUTPUT_DETAIL = "The code finished without errors, but answer was not assigned and nothing was printed."


@dataclass(frozen=True)
class ToolRetryPolicy:
    template: PromptTemplate
    sandbox: SandboxSettings


@dataclass(frozen=True)
class RetriedBatch:
    generations: list[list[Generation]]
    retries: list[list[ToolRetry | None]]


@dataclass(frozen=True)
class _FailedSample:
    row: int
    sample: int
    generation: Generation
    status: ExecutionStatus
    error: str


def build_tool_retry_policy(template: PromptTemplate, sandbox: SandboxSettings) -> ToolRetryPolicy:
    if template.tool_use is None:
        raise ConfigError(f"--retry-on-sandbox-error needs a tool-use prompt; '{template.name}' has no tool_use section")
    if template.tool_use.error_message is None:
        raise ConfigError(f"--retry-on-sandbox-error needs tool_use.error_message in prompt '{template.name}'")
    return ToolRetryPolicy(template=template, sandbox=sandbox)


def retry_sandbox_errors(
    ids: Sequence[str],
    messages: Mapping[str, Sequence[ChatMessage]],
    outputs: Sequence[Sequence[Generation]],
    backend: GeneratorBackend,
    sampling: SamplingConfig,
    seed: int,
    batch_size: int,
    policy: ToolRetryPolicy,
) -> RetriedBatch:
    generations = [list(group) for group in outputs]
    retries: list[list[ToolRetry | None]] = [[None] * len(group) for group in outputs]
    failed = _find_sandbox_errors(outputs, policy.sandbox)
    if not failed:
        return RetriedBatch(generations, retries)
    feedback = [policy.template.render_tool_error(item.error) for item in failed]
    prompts = [
        backend.format_prompt(_retry_messages(messages[ids[item.row]], item.generation.text, text))
        for item, text in zip(failed, feedback)
    ]
    keys = [f"{RETRY_SEED_PREFIX}:{ids[item.row]}:{item.sample}" for item in failed]
    second = _generate_single(backend, prompts, keys, replace(sampling, num_samples=1), seed, batch_size)
    for item, text, generation in zip(failed, feedback, second):
        outcome = solve_with_tool(generation.text, policy.sandbox)
        retries[item.row][item.sample] = ToolRetry(
            first_status=item.status.value,
            error=item.error,
            feedback=text,
            first_completion=item.generation.text,
            first_stats=CompletionStats.from_generation(item.generation),
            retry_status=outcome.status.value,
        )
        generations[item.row][item.sample] = generation
    return RetriedBatch(generations, retries)


def retry_status_counts(records: Iterable[RunRecord]) -> dict[str, int]:
    counts = Counter(
        retry.retry_status
        for record in records
        for retry in (record.tool_retries or ())
        if retry is not None
    )
    return dict(sorted(counts.items()))


def first_attempt_records(records: Sequence[RunRecord]) -> list[RunRecord]:
    return [_first_attempt(record) for record in records]


def _first_attempt(record: RunRecord) -> RunRecord:
    if record.tool_retries is None:
        raise RunRecordError(
            f"Record '{record.id}' was not generated with --retry-on-sandbox-error; it has no first attempts to restore"
        )
    completions = tuple(
        text if retry is None else retry.first_completion for text, retry in zip(record.completions, record.tool_retries)
    )
    stats = tuple(
        current if retry is None else retry.first_stats
        for current, retry in zip(record.completion_stats, record.tool_retries)
    )
    return replace(record, completions=completions, completion_stats=stats, tool_retries=None)


def _find_sandbox_errors(outputs: Sequence[Sequence[Generation]], sandbox: SandboxSettings) -> list[_FailedSample]:
    failed: list[_FailedSample] = []
    for row, group in enumerate(outputs):
        for sample, generation in enumerate(group):
            result = solve_with_tool(generation.text, sandbox)
            if result.status in RETRY_STATUSES:
                detail = result.error or (NO_OUTPUT_DETAIL if result.status is ExecutionStatus.NO_OUTPUT else "")
                failed.append(_FailedSample(row, sample, generation, result.status, detail or result.status.value))
    return failed


def _retry_messages(messages: Sequence[ChatMessage], completion: str, feedback: str) -> list[ChatMessage]:
    return [
        *messages,
        {"role": ASSISTANT_ROLE, "content": completion},
        {"role": USER_ROLE, "content": feedback},
    ]


def _generate_single(
    backend: GeneratorBackend,
    prompts: Sequence[str],
    keys: Sequence[str],
    sampling: SamplingConfig,
    seed: int,
    batch_size: int,
) -> list[Generation]:
    generations: list[Generation] = []
    for start in range(0, len(prompts), batch_size):
        chunk_keys = keys[start : start + batch_size]
        outputs = backend.generate(prompts[start : start + batch_size], sampling, derive_batch_seed(seed, chunk_keys))
        if len(outputs) != len(chunk_keys) or any(len(group) != 1 for group in outputs):
            raise GenerationError(f"Backend returned {[len(group) for group in outputs]} retry samples, expected 1 each")
        generations.extend(group[0] for group in outputs)
    return generations
