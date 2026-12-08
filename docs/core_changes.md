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

## Verified SFT data and QLoRA training (2026-11-28)

**Problem.** In `mamaylm_gemma3_4b_it__tool_use_python__val__full_v2_retry1` (94.1%), 14 of the 18 errors are in N-ROUND, F-REDUCE, F-MIXED and U-MASS, plus 2 in N-GCD and 1 in D-MUL10. Every one of them is code that ran fine but computed the wrong quantity, so these skills are left to fine-tuning instead of more prompt rules. In the 1,220 train-split rows, all six skills have `hints`; only F-MIXED has non-empty `steps`.

**Changes.**
- `scripts/build_sft_data.py` with `configs/sft_data.yaml` (logic in `src/math_solver/sft_data.py` and `src/math_solver/sft_filters.py`):
  - Uses train-split rows only. Shared ids or (case/space-normalized) statements with the validation split raise an error, both when the rows are loaded and again on the exported file.
  - Runs the configured passes in order. Each pass only gets rows that are still below their target: 1 verified trace for strong skills, 3 distinct traces for weak skills. Defaults: `self_greedy` (all rows), `self_sampled` (weak rows, 3 samples at T=0.7), `hints` (3 samples, with the row's `hints`/`steps` and the N-ROUND half-up guidance from `prompts/hints/tool_use_python_hints.yaml` appended to the user message), following STaR rationalization (https://arxiv.org/abs/2203.14465).
  - Each pass is a normal resumable run file (`outputs/sft/<name>/<pass>.jsonl`, split `train`) written through `run_generation`, so a disconnect loses at most one batch. `--export-only` re-filters and re-exports finished pass files without loading a model. `--rows-per-skill N` limits the build for smoke runs.
  - A sample is kept only if every check passes, in this order:
    - not truncated and not garbage;
    - sandbox status `ok`, and an exact match with gold via the same `solve_with_tool` and `is_exact_match` as `score_run.py`;
    - not a literal answer: code with no computation is rejected, and code whose only operation is `Fraction(a, b)` must use numbers from the statement;
    - for N-ROUND: no `round`, `floor`, `ceil` or `trunc`, no Decimal rounding without `ROUND_HALF_UP`, and no `//`/`int()` truncation without a half-up step;
    - no leak phrase (`підказ`, `вчител`, `учител`, ...);
    - no `Відповідь:` before the executed code block.
  - Accepted completions are cut after the executed code block and get a new final line, `Відповідь: <verified sandbox answer>`.
  - Export (`outputs/sft/<name>/train.jsonl`): every message list is the plain `tool_use_python` prompt, never the hinted one. Strong skills get 1 trace per solved row; weak skills get up to 3 distinct traces, and a row with only 1 is duplicated to 2 copies. The order is shuffled with the config seed. `summary.json` and the log hold per-pass and per-skill tables (pass rate, coverage before and after the hint pass, distinct traces, exported count, rejection reasons), and they list weak skills below `coverage_threshold` (0.9) as Qwen3 fallback candidates.
- `scripts/train_qlora.py` with `configs/qlora.yaml` (torch-free logic in `src/math_solver/sft_encode.py` and `src/math_solver/qlora_config.py`, GPU code in `src/math_solver/qlora_trainer.py`):
  - Checks that every example's prompt messages equal the current `tool_use_python` rendering, and repeats the validation-overlap check.
  - Labels mask everything up to and including `<start_of_turn>model\n`. The prompt ids are exactly what `HFBackend` feeds at inference (same `render_generation_prompt` and `PROMPT_TOKENIZE_KWARGS`). Only the reply and its `<end_of_turn>` token are trained. Examples longer than `max_seq_len` are dropped and counted.
  - Training setup: 4-bit NF4 with fp32 compute (`prepare_model_for_kbit_training`), LoRA r=16/alpha=32/dropout=0.05 on q/k/v/o/gate/up/down projections outside the vision tower, cosine LR 1.5e-4 with 3% warmup, effective batch 16, 3 epochs, gradient checkpointing, seed 42.
  - Saves an adapter after every epoch (`outputs/adapters/<run>/<run>-epoch<N>`, with `training_meta.json`) and a resumable Trainer checkpoint every `save_steps`. A non-finite loss aborts the run, and a short greedy generation after training fails the run if every completion is garbage.
  - `--dry-run` stops before loading the model. `--tokenizer mock` (dry-run only) uses `MockChatTokenizer`, a character-level Gemma-format tokenizer, for CPU tests.
- Core:
  - New `src/math_solver/chat_format.py`, now used by `HFBackend.format_prompt`/`generate`, so training and inference share one prompt-rendering path.
  - `hf_backend.load_model`/`load_tokenizer` are public.
  - `tool_use.find_code_block` returns the block that `extract_python_code` executes.
  - `RunSettings` accepts the `train` split (the `run_inference.py --split` choices are unchanged).
  - `structured.build_dataclass` supports `tuple[<dataclass>, ...]` fields.
- `notebooks/colab.ipynb` gains sections 10 (SFT data), 11 (dry run, then training) and 12 (val runs for each epoch adapter, plus per-skill deltas against the base run).

**Verification.**
- Tests (524 pass):
  - `tests/test_sft_filters.py`: literal and rounding cases, leak phrases, canonicalization.
  - `tests/test_sft_data.py`:
    - config and hint prompt loading;
    - every rejection reason;
    - an end-to-end mock build: per-pass rows 9/6/6, balancing, plain prompts in the export, canonical answer lines;
    - resume with zero generations, `--export-only`;
    - validation-overlap errors, and Ukrainian inflections of the leak stems.
  - `tests/test_sft_encode.py`:
    - masked prompt ids equal the inference prompt ids, and labels start at the reply and end at `<end_of_turn>`;
    - `HFBackend` uses the shared helpers;
    - template rewrites, prompt drift and validation rows are rejected;
    - padding;
    - the requested QLoRA defaults;
    - a `train_qlora.py --dry-run` CLI run.
- CPU mock smoke on the real train rows (2 per skill):
  - The default mock model gets every sample rejected as `wrong_answer`, and the build stops with "No verified completions".
  - A gold-aware mock model gives 80 examples, with every weak skill at 3 traces (N-ROUND at 2: its self coverage is 0.0 because all `round()` traces are rejected, and it is 1.0 after hints).
  - That run caught that the stem `підказк` misses the locative `підказці`, so the stem is now `підказ`.
  - `train_qlora.py --dry-run --tokenizer mock` on that export: 80 examples, labels start right after `<start_of_turn>model\n`.

## QLoRA results and section 12 precision (2026-12-07)

**SFT data** (`outputs/sft/mamaylm_tool_use_v1`, MamayLM on an L4 in bf16):

| Pass | Rows | Samples | Accepted |
|---|---|---|---|
| `self_greedy` | 1220 | 1220 | 898 |
| `self_sampled` | 254 | 762 | 298 |
| `hints` | 412 | 1236 | 551 |

- Exported 1,405 examples.
- Four weak skills stayed below the 0.9 coverage threshold after the hint pass: F-MIXED 0.556, F-REDUCE 0.622, N-ROUND 0.729 and U-MASS 0.889.
- The adapter was trained without the Qwen3 fallback, so validation could show first whether the missing coverage hurts.
- The most common rejections were `wrong_answer` 657, `sandbox_no_code` 333 and `literal_answer` 250. In the hint pass, 286 of 1,236 samples had no code block, mostly U-MASS (73/129) and U-LEN (43/69).

**Validation** (`tool_use_python`, `--retry-on-sandbox-error`, tag `full_v2_retry1`), correct out of 306:

| Run | All | 6 weak skills (63 rows) | Other 23 skills |
|---|---|---|---|
| base | 288 | 46 | 242 |
| `mamaylm-tool-sft-v1-epoch1` | 298 | 55 | 243 |
| `mamaylm-tool-sft-v1-epoch2` | 298 | 55 | 243 |
| `mamaylm-tool-sft-v1-epoch3` | **302** | 59 | 243 |

- No epoch regressed any non-weak skill.
- Epoch 3 changes against base: N-ROUND 7 → 12/12, F-MIXED 4 → 7/7, F-REDUCE 8 → 11/11, N-GCD 8 → 10/10, U-MASS 8 → 9/11, D-MUL10 11 → 10/12.
- The 4 remaining epoch 3 errors are two rare subtypes:
  - D-MUL10 integer ÷ 10ⁿ with a fraction gold (`207 : 10 → 207/10`, `138 : 10 → 69/5`). The model wrote `207 / 10` instead of `Fraction(207, 10)`. Only 4 of the 48 D-MUL10 train rows have a fraction gold, so fine-tuning weakened the prompt rule.
  - U-MASS "X т Y ц → центнери" (`16 т 3 ц → 163`). The model multiplied by 100 instead of 10. There are 2 such train rows.

**Kaggle test score:**

| Submission | Score |
|---|---|
| `mamaylm_gemma3_4b_it__tool_use_python__test__lora-mamaylm-tool-sft-v1-epoch3__full_v2_retry1.csv` | **0.99157** |
| `mamaylm_gemma3_4b_it__tool_use_python__test__full_v2_retry2.csv` (prompt + tool use, no LoRA) | 0.88295 |

**Notebook section 12:**
- `EVAL_PRECISION = "4bit-fp32"` is passed to `run_inference.py`. The base run was a T4 4-bit run, and the adapter is trained on the 4-bit model. Before this change, `auto` would have evaluated in bf16 on an L4 or A100.
- The cell defines `SFT_CONFIG` and `QLORA_CONFIG` itself, so after a disconnect it needs only sections 1–6. Rerunning section 11 would resume from the last checkpoint and overwrite the final epoch adapter.
