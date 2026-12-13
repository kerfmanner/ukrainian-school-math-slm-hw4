---
license: gemma
language:
- uk
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
tags:
- math
- education
- ukrainian
- tool-use
- qlora
- lora
---

# MamayLM-4B for Ukrainian grade 5 math (QLoRA adapter)

A LoRA adapter for [MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0). Given a grade 5 math problem in Ukrainian, the model writes a short Python snippet that assigns the result to `answer`. Running that snippet gives the final answer.

**Take the answer from the executed code, not from the model's text.** The `Відповідь:` line is written before any code runs and can be wrong.

## Results

Exact match on a fixed, skill-stratified validation split (306 problems, 29 skills, seed 42), with greedy decoding and one retry when the code fails:

| Model | Accuracy | Six weak skills (63 problems) |
|---|---|---|
| MamayLM-4B, same prompt, no adapter | 94.1% (288/306) | 46/63 |
| **This adapter (epoch 3)** | **98.7% (302/306)** | **59/63** |

Kaggle test score: **0.99157**.

The epoch was chosen on this validation split, so 98.7% is slightly optimistic.

| Weak skill | Problems | Base | Adapter |
|---|---|---|---|
| Rounding (N-ROUND) | 12 | 7 | 12 |
| Reducing fractions (F-REDUCE) | 11 | 8 | 11 |
| Mixed numbers (F-MIXED) | 7 | 4 | 7 |
| Greatest common divisor (N-GCD) | 10 | 8 | 10 |
| Units of mass (U-MASS) | 11 | 8 | 9 |
| Decimals × and ÷ by powers of 10 (D-MUL10) | 12 | 11 | 10 |

## Usage

The [project repository](https://github.com/kerfmanner/ukrainian-school-math-slm-hw4) contains the prompt, the Python sandbox and the retry logic. Use it to reproduce the results. You need a GPU, and the competition CSV files in `data/raw/`.

```bash
git clone https://github.com/kerfmanner/ukrainian-school-math-slm-hw4.git
cd ukrainian-school-math-slm-hw4
uv sync --extra gpu
uv run python scripts/make_split.py
uv run hf download {{repo_id}} --local-dir adapter

uv run python scripts/run_inference.py --model mamaylm_gemma3_4b_it \
  --adapter-path adapter --prompt tool_use_python --split val \
  --precision 4bit-fp32 --retry-on-sandbox-error --run-tag final
uv run python scripts/score_run.py \
  --run outputs/runs/mamaylm_gemma3_4b_it__tool_use_python__val__lora-adapter__final.jsonl
```

For test predictions, use `--split test` and replace `__val__` with `__test__` in the run path. Scoring then writes the submission CSV to `outputs/submissions/`.

To load only the weights:

```python
import torch
from peft import PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig, Gemma3ForConditionalGeneration

BASE_MODEL = "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, padding_side="left")
quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float32,
)
model = Gemma3ForConditionalGeneration.from_pretrained(
    BASE_MODEL, quantization_config=quantization, torch_dtype=torch.float32, device_map="auto"
)
model = PeftModel.from_pretrained(model, "{{repo_id}}").eval()
```

Use the prompt from [`prompts/tool_use_python.yaml`](https://github.com/kerfmanner/ukrainian-school-math-slm-hw4/blob/main/prompts/tool_use_python.yaml); the adapter was trained only on that format. Run generated code in a sandbox.

## Training

**Data.** 1,405 examples built from the 1,220 training problems of the course's Kaggle competition. No validation problem was used.

- The base model wrote all the solutions itself: one greedy pass, one sampled pass, and one pass with the problem's hints in the prompt, following [STaR](https://arxiv.org/abs/2203.14465). The hints were removed from the final training examples.
- A solution was kept only if its executed answer exactly matched the reference answer.
- Solutions that printed a bare number, repeated the hints or rounded incorrectly were rejected.
- 1,747 of 3,218 generated samples passed. Weak skills got up to three different solutions per problem.

**Method.** [QLoRA](https://arxiv.org/abs/2305.14314) on the 4-bit NF4 base model. Only the model's reply was trained on, not the prompt.

| Setting | Value |
|---|---|
| Rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | Attention and MLP projections of the language model |
| Learning rate | 1.5e-4, cosine, 3% warmup |
| Effective batch size | 16 |
| Epochs | 3 |
| Max sequence length | 1024 |
| Seed | 42 |

## Limitations

- **Tonnes and centners:** it often fails on problems like "16 т 3 ц у центнерах", using 100 centners per tonne instead of 10.
- **Fraction or decimal answers:** for an integer divided by 10, 100 or 1000, the dataset expects a fraction (`207/10`), but the model often gives a decimal (`20.7`).
- **Fractional part of a mixed number:** it sometimes returns the whole value as a decimal.
- **Scope:** it was trained and tested on 29 types of short grade 5 problems in one dataset. Other topics, grades and languages are untested.
- **Not a tutor:** explanations are brief and were not evaluated. Only final answers were checked.

## License

The base model is a Gemma derivative, so this adapter is subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). See `NOTICE`.
