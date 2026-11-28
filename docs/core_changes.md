# Core changes

## Colab inference pipeline (`scripts/run_inference.py`)

- Generator backends behind one interface (`src/math_solver/generation.py`): `hf` (GPU, `hf_backend.py`) and `mock` (CPU tests).
- `--precision auto|bf16|4bit-fp32`: `auto` picks bf16 on GPUs with native bf16 support (L4/A100) and 4-bit NF4 with float32 compute on T4. An explicit `bf16` request on a T4 raises an error.
- Gemma chat template is applied per prompt, with left padding for batched generation.
- Output is resumable JSONL under `outputs/runs/<model>__<prompt>__<split>[__lora-<name>][__<tag>].jsonl`, one record per problem (`id`, `skill`, `model_id`, `prompt_name`, `prompt_text`, `completions`, `completion_stats`, `generation_params`). A restart skips finished IDs, repairs a half-written last line, and refuses to resume if settings or prompt text changed.
- If every completion in the first batch is garbage, the run aborts before writing.
- Dependencies: the existing `gpu` extra in `pyproject.toml`, no vLLM. The Colab install keeps the preinstalled torch through a constraint file.

## Offline scoring (`scripts/score_run.py`)

- Runs on CPU from any run JSONL: extraction, Python sandbox for tool-use prompts, majority voting when `num_samples > 1`, and canonical normalization.
- `val`: overall, per-skill and per-extraction-method accuracy. Writes `outputs/reports/<run>__errors.jsonl` and `<run>__metrics.json`.
- `test`: builds the submission in `sample_submission.csv` order and runs `scripts/validate_submission.py`. Runs from the mock backend and from models not allowed for submission are refused.

## Run report viewer (`scripts/render_run_report.py`, 2026-11-27)

- Renders one run, or several runs on the same split, as one self-contained HTML file. It needs no server and no new dependencies.
  - Default output: `outputs/report_views/<run>__report.html`, or `<runA>__vs__<runB>__report.html` when comparing.
- What the page shows:
  - Run cards: model, prompt, GPU/precision, decoding, and tiles for accuracy, unparsed, garbage, truncated and token counts.
  - Comparison panel: accuracy on the problems all runs share, problems only one run solved, all/none correct, answers that differ.
  - Accuracy per skill (worst first), accuracy per extraction method, completion health, and token-length histograms.
  - Problem explorer: filter by text (optionally inside completions), skill, method, health issue, each run's outcome (correct/wrong/missing) and "answers differ". Clicking a row shows the question, the correct answer and each run's completions side by side, with `Відповідь:` lines highlighted. It also shows vote distributions, extracted code and sandbox output for tool-use runs, and the prompt text.
- Numbers come from the same functions as `score_run.py` (`score_records`, `evaluate_scored`, `metrics_payload`), so accuracies match `__metrics.json` exactly. Shared helpers `load_run_file` and `scoring_options` moved into `scoring.py`. `SampleAnswer` gained `tool_detail`, which holds the sandbox error or output.
- Model text is embedded as JSON with `<`, `>` and `&` escaped, and inserted with text nodes only, so completions can't inject HTML or scripts. `--max-completion-chars` caps completion and prompt length.
- Page template: `src/math_solver/run_report_template.html`. Logic: `src/math_solver/run_report.py`. Tests: `tests/test_run_report.py`.

## Health check: digit-masked repetition detection (2026-11-27)

**Problem.** In the `smoke20` validation run, MamayLM's completion for `e6f1cf` (`54416 : 8`) looped until it hit the 1024-token limit ("26. Переносимо наступну цифру (1)… 0 (остача) 1 4 6 4 4 4 4"). It was flagged only as `truncated`. The step numbers go up and the digit run grows each time, so the loop is not an exact repeat and all existing repetition checks missed it.

**Change** (`src/math_solver/health.py`):

- `mask_digits` replaces each run of digits (including space-separated runs such as `1 4 6 4 4`) with `#` and collapses whitespace.
- A new check, `_has_masked_periodic_tail`, takes the last `masked_tail_window_chars` (600) characters of the masked text. It flags the completion as `repetitive` if that tail is exactly periodic with a period of at most `600 // min_masked_tail_repeats` (200) characters, so the pattern repeats at least 3 times.
- False-positive guards:
  - The check is skipped when the masked text is shorter than 600 characters.
  - Only the end of the text is checked. A legitimate solution with repeated structure, such as a per-number divisibility check or long division, ends with a summary and a `Відповідь:` line, which breaks the periodic pattern. A degenerate loop runs until the text is cut off.
- The existing checks (n-gram diversity and the raw-character periodic tail) are unchanged.
- `garbage` still covers only empty, garbled or repetitive output. Truncation alone, including truncation without an answer marker, does not count as garbage.

**Verification.**

- New tests in `tests/test_health.py`:
  - the counting-loop pattern from the smoke run, and a regression test showing it is missed when masking is off;
  - an inline "крок N" loop;
  - the length guard;
  - legitimate long division and a divisibility enumeration, both longer than 600 masked characters.
- On the 40 `smoke20` completions, only MamayLM `e6f1cf` is flagged (`repetitive` + `truncated`). All 20 Gemma completions are clean.
- The fail-fast check is not affected: it aborts only when every completion in the first batch is garbage.

## Few-shot examples as chat turns (2026-11-27)

**Problem.** In `gemma3_4b_it__few_shot_direct__val__full` (41.2%), all examples and the new problem were in one user turn as a `Задача: … / Відповідь: …` list. Gemma kept writing the list:
- 289/306 completions start by repeating `Задача:`.
- 138/306 never answer the actual problem. They make up new problems instead, and the extractor takes the last `Відповідь:`, which belongs to a made-up problem.
- On the 118 rows where only the actual problem was answered, accuracy was 75.4%.

**Change.**
- `FewShotSpec.layout` (`src/math_solver/prompts.py`) is `chat` (default) or `inline` (the old single-turn layout).
  - In `chat`, each example is a `user` turn rendered from the prompt's own `user` template with the example's statement and topic, followed by an `assistant` turn rendered from `few_shot.example`. The new problem is the last `user` turn.
  - Validation: a chat `few_shot.example` must contain `{{answer}}` and the answer marker. `{{examples}}` is allowed only with `inline`.
- `PromptTemplate.max_new_tokens` is an optional per-prompt token cap. Precedence in `resolve_sampling` is CLI `--max-new-tokens`, then the prompt, then `inference.max_new_tokens`.
- `prompts/few_shot_direct.yaml`: chat layout, assistant turn `Відповідь: {{answer}}`, `max_new_tokens: 64`.
- `prompts/few_shot_cot.yaml`: chat layout, assistant turn `{{solution}}\nВідповідь: {{answer}}`, with no token cap.
- The examples themselves are unchanged (same pool, seed and selection), so the rerun changes only the layout and the token cap.

## Tool use: pre-loaded sandbox names, single-turn prompt, sandbox-error retry, vote fix (2026-11-28)

**Problem.**
- In `gemma3_4b_it__tool_use_python__val__full`, 14 of 20 sandbox failures were `NameError: name 'math' is not defined`. The prompt said to use `math` functions but also "no imports", so the model called `math.gcd(...)` without importing it.
- The prompt told the model "you will receive the execution result", but the run is single-turn. The model never sees the result and guesses its own `Відповідь:` line.
- D-MUL10 gold answers write integer ÷ 10ⁿ as a reduced fraction (`287 : 10 → 287/10`, `626 : 1000 → 313/500`; 4/4 such rows in the train-only part of the split). Every model answered with decimals, which cost 4 val rows in every run.
- With `num_samples > 1`, a failed sandbox sample still voted with the answer from its `Відповідь:` text. Two failed samples could outvote one valid sandbox answer, and the completion shown for a `tool` prediction could come from a failed sample.

**Changes.**
- Sandbox (`src/math_solver/sandbox_runner.py`):
  - `math`, `Fraction`, `Decimal` and `ROUND_HALF_UP` are pre-loaded into the execution globals, but only when their module is in `sandbox.allowed_modules`. `math` is the same restricted namespace that `import math` returns. Static checks and the builtins whitelist are unchanged.
  - Errors carry a short traceback limited to the model's own code (at most 3 frames, with source lines). `tool_use.py` keeps the tail of long errors so the exception line is never cut. The code filename shown is `<code>`.
- `prompts/tool_use_python.yaml`:
  - States that `math`, `Fraction` and `Decimal` are pre-loaded.
  - Adds the D-MUL10 rule (write integer ÷ 10/100/1000 as `Fraction(287, 10)`; excludes quotient, remainder and whole-part questions; use plain division when the dividend is a decimal).
  - Replaces the "you will receive the result" line with a plain answer-marker instruction.
  - Adds `tool_use.error_message` (must contain `{{error}}`).
  - The other prompts are unchanged, so their val logs stay reproducible. `tool_use.result_message` is still unused and was left as-is.
- `scripts/run_inference.py --retry-on-sandbox-error` (default off; logic in `src/math_solver/tool_retry.py`):
  - Retries each sample at most once when its sandbox status is `error`, `rejected` (syntax error or blocked import) or `no_output`. `timeout` and `no_code` are not retried.
  - The retry conversation is: original messages, then the first completion as an assistant turn, then `error_message` with the traceback, rejection reason or a no-output note. Retries are generated in batches of at most `batch_size`, with seeds derived from the batch seed.
  - The run JSONL keeps the final text in `completions`, so scoring and reports work unchanged. A per-sample `tool_retries` field (`null`, or `{first_status, error, feedback, first_completion, first_stats, retry_status}`) records the retry. `generation_params` gains `max_tool_retries` and `tool_retry_on`, and both are part of the resume check. Runs without the flag write exactly the old record format.
  - Only `tool_use` prompts with an `error_message` accept the flag. Anything else exits with a config error.
- `scripts/score_run.py --first-attempt`: restores every retried sample to its first completion and scores the run as if no retries had happened. Reports are written as `<run>__first_attempt__{errors.jsonl,metrics.json}`. Greedy first attempts are generated in the same batches as in a run without the flag, so one `--retry-on-sandbox-error` run gives both scores. The flag refuses run files without `tool_retries`.
- Voting (`src/math_solver/scoring.py`): when at least one sample has a valid sandbox answer, only sandbox answers vote. Text answers from failed samples are ignored but still count in `num_samples`, so agreement stays relative to all samples. Without any valid sandbox answer, the text answers vote as before. Ties still break deterministically by vote count, then marker/boxed extraction, then the earliest sample. The completion shown always comes from a sample that supports the winning answer. Single-sample scores are unchanged.

**Verification.**
- Tests:
  - `tests/test_tool_use.py`: pre-loaded names without imports, following `allowed_modules`, restricted `math`, dunder access still rejected, traceback content, long-traceback tail.
  - `tests/test_prompts.py`: `error_message` rendering and validation, prompt wording.
  - `tests/test_tool_retry.py`: runtime-error, `SyntaxError`, blocked-import and `no_output` retries; timeout not retried; per-sample retries within batch size; resume check; first-attempt restore equal to a run without the flag (both the helper and `score_run.py --first-attempt`); CLI flag checks.
  - `tests/test_scoring.py`: failed samples ignored, sandbox answer beats a text majority, text fallback when no sandbox answer is valid, deterministic tie by first sample, normalization before voting.
- Re-scoring all existing run files changes only `gemma3_4b_it__tool_use_python__val__full`: 272 → 274 correct (88.9% → 89.5%). That change comes from the pre-loaded names, since sandbox errors drop from 15 to 1. All other runs score exactly as before.
