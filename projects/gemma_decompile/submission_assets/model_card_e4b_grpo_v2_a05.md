---
base_model: google/gemma-4-E4B-it
datasets:
- johmaru/gemma-decompile-halo
- johmaru/gemma-decompile-eval
language:
- en
- code
library_name: transformers
license: other
license_name: gemma
license_link: https://ai.google.dev/gemma/terms
pipeline_tag: text-generation
tags:
- halo-competition
- whitecircle-halo
- gemma4
- decompilation
- grpo
- rlvr
- c11
---

# johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged

Built for the **White Circle Halo Competition** (`ft-gemma` track, Team lead: `@johmaru`).

> **Primary Final Submission Checkpoint**: For our stronger **Thinking-ON + Parallel GPTQ BF16** flagship model (**`28.55%` Official HF / `31.02%` Modal Macro Pass@1**, **`47.38%` Standard Pass@1**, **`43.61%` Combined Micro Pass@1**), see [`johmaru/revenant-e4b-thinking`](https://huggingface.co/johmaru/revenant-e4b-thinking) and our writeup [`johmaru/halo-gemma4-decompile-writeup`](https://huggingface.co/spaces/johmaru/halo-gemma4-decompile-writeup). This repository preserves our fast **Thinking-OFF** Offline GRPO v2 checkpoint.

## Model Summary

`johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged` is a post-trained **Gemma-4 E4B-it** (`google/gemma-4-E4B-it`) model trained with **Halo 1.3.0** to decompile stripped x86-64 System V assembly (`-O1/-O2/-O3`) paired with headless Ghidra pseudo-C into clean, zero-warning, compiler-verified C11 implementations.

Key method (**Sign-Guaranteed On-Policy Offline GRPO v2**):
1. **On-policy `K=6` rollouts** sampled from base `google/gemma-4-E4B-it` (`temperature=1.0`, Thinking OFF via `gemma4-text-thinking-toggle.jinja`), preserving natural pre-fence analysis and preventing the comment-loop collapse observed in off-policy SFT.
2. **Strict pass-gated rewards** `{1.00, 0.95, 0.05, 0.00}` over mixed groups (`1 <= num_pass <= 5`, `johmaru/gemma-decompile-halo:offline_grpo_v2`, 369 train / 52 test groups), mathematically guaranteeing that every failing candidate receives strictly negative `z_norm` advantage while every full-pass candidate receives strictly positive advantage.
3. **Bounded Halo Offline GRPO LoRA training** (`projects/gemma_decompile/configs/halo/offline_grpo_v2_gemma4_e4b_lora.yaml`): `loss_type=dapo`, `advantage_method=z_norm`, `kl_beta=0.05`, `initial_min_log_prob=-0.5`, `min_log_prob=-1.8`, `learning_rate=1.5e-5` (cosine, 8 warmup steps), `lora_r=64`, `lora_alpha=128`, 7 target projections (`q/k/v/o/gate/up/down_proj`), 1.0 epoch (**277 steps**) on `1x H200`.
4. **FP32-accumulated half-scale LoRA merge**: checkpoint-277 merged into BF16 base weights via `merge_sft_lora.py --streaming --lora-alpha-scale 0.5` (computing `(alpha/r) * (B @ A)` in FP32 with effective `lora_alpha=64, r=64`, 258/258 tensors, then casting to BF16).

## Evaluation Results (Same-Job 3-Repeat Holdout Benchmark)

Measured side-by-side against `google/gemma-4-E4B-it` in the same `1x H200` job (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, `clang-18` `CVerifier`, BF16, Thinking OFF, `temperature=0.0`, `max_model_len=24576`, `max_tokens=8192`, `concurrency=32`, `seeds=[42, 43, 44]`) on `johmaru/gemma-decompile-eval` (96 unique holdout functions, 0 training overlap; 0 API/format/truncation errors across all 1,440 evaluations):

| Suite | Metric | Base `gemma-4-E4B-it` | This Model (`grpo-v2-a05`) | Delta |
|---|---|---:|---:|---:|
| **Macro Suite (0.5/0.5)** | **Pass@1** | **21.45% ± 2.48%** | **26.62% ± 1.62%** | **+5.17 pp (+24.1% rel)** |
| **Macro Suite (0.5/0.5)** | **Perfect Clean (`r=1.0`)** | 19.91% ± 2.61% | **24.38% ± 1.74%** | **+4.48 pp (+22.5% rel)** |
| **Combined Micro (N=240)** | **Pass@1** | 36.39% ± 0.64% | **40.14% ± 1.05%** | **+3.75 pp (+10.3% rel)** |
| **Standard (N=216)** | **Pass@1** | 40.12% ± 0.27% | **43.52% ± 1.67%** | **+3.40 pp (O1 +4.63, O2 +1.85, O3 +3.70)** |
| **Hard (N=24)** | **Pass@1** | 2.78% ± 4.81% | **9.72% ± 4.81%** | **+6.94 pp (3.50x; SIMD 5.56% -> 33.33%)** |
| Combined Micro (N=240) | Mean Reward | 0.7315 ± 0.0024 | **0.7410 ± 0.0156** | +0.0095 |
| Standard / Hard | Compile Rate (trade-off) | 95.52% / 77.78% | 93.67% / 69.44% | -1.85 pp / -8.33 pp |
| All Suites | Truncation Rate | 0.00% | 0.00% | 0.00 pp |

*Baseline comparison note*: Single-shot development ablations (`concurrency=8`, `eval_holdout.py`) recorded Base E4B at `43.98% / 8.33%`, whereas the official same-job 3-repeat harness (`eval_submission.py`, `concurrency=32`, identical `clang-18` verifier and `1910.8` mean prompt tokens) records `40.12% ± 0.27% / 2.78% ± 4.81%` due to vLLM 0.32.0 FlashAttention-4 BF16 continuous-batching 1-ULP tie-breaks along ~1,800-token pre-fence reasoning traces; on stock `hopper-1.3.0` images without `vllm`/`clang`, `eval_submission.py` falls back zero-install to `transformers` + preinstalled `gcc`.

## How to Reproduce Evaluation

```bash
python projects/gemma_decompile/scripts/eval_baseline/eval_submission.py \
  --baseline-model google/gemma-4-E4B-it \
  --model johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged \
  --eval-dataset johmaru/gemma-decompile-eval \
  --seeds 42,43,44 \
  --output-dir /tmp/halo_decompile_eval
```

## Limitations & License

- Strict-pass gating trades raw compile rate (`-1.85 pp` Standard, `-8.33 pp` Hard) for execution-verified Pass@1 gains and shows minor dips on `array_pointer` (`-3.70 pp`) and `state_machine` (`-2.78 pp`); `hard_jumptable_fsm` and `hard_struct_layout` remain at `0.00%`.
- Trained and evaluated on synthetic single-TU / small multi-function x86-64 System V C11 functions rather than full stripped binaries.
- Derived from `google/gemma-4-E4B-it` and subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
