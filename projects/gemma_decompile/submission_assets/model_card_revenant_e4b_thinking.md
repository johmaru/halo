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
- gptq-bf16
- c11
---

# Revenant-E4B-Thinking (`johmaru/revenant-e4b-thinking`)

Built for the **White Circle Halo Competition** (`ft-gemma` track & `modal` partner track, Team lead: `@johmaru`).

> **Related Sibling Checkpoint**: Looking for lower-latency **Thinking-OFF** decompilation (~1,800 completion tokens vs ~4,600)? See our companion checkpoint [`johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged`](https://huggingface.co/johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged) (`21.45% → 26.62%` Macro Pass@1 under Thinking-OFF). Full technical writeup: [`johmaru/halo-gemma4-decompile-writeup`](https://huggingface.co/spaces/johmaru/halo-gemma4-decompile-writeup).

## Model Summary

**Revenant-E4B-Thinking** (`johmaru/revenant-e4b-thinking`) is a post-trained **Gemma-4 E4B-it** (`google/gemma-4-E4B-it`) checkpoint trained with unmodified **Halo 1.3.0** to reconstruct clean, zero-warning, execution-verified C11 code from stripped x86-64 System V assembly (`-O1/-O2/-O3`) paired with headless NSA Ghidra pseudo-C.

It combines three core mechanisms validated through controlled ablations on Hugging Face Jobs and Modal H200 clusters:

1. **Thinking-ON Sign-Guaranteed On-Policy Offline GRPO (`v4.5-curated`)**:
   - Trained on [`johmaru/gemma-decompile-halo:offline_grpo_thinking_on_v4_5`](https://huggingface.co/datasets/johmaru/gemma-decompile-halo) (`529` train / `68` test groups = `2,864` / `373` expanded trajectories; **0 holdout leaks** across all 96 evaluation functions):
     - `410` Gate-1 `K=6` mixed on-policy Thinking-ON groups from `google/gemma-4-E4B-it`,
     - `57` high-confidence curated `K=16` deep-mined hard groups (`pass >= 2/16` and clean trace `<= 6,000` tokens, filtering `297` noisy/unsolved tasks to prevent weight over-drift), and
     - `62` `K=1` median-length zero-warning KL retention anchors (`drop_degenerate_groups: false`, supplying pure k3 KL retention gradients on already-mastered tasks).
   - **Group-relative sign-guaranteed rewards `{1.00, 0.98, 0.93, 0.15, 0.00}`**: `1.00` for concise Clean Pass (`<= L_med`), `0.98` for longer Clean Pass, `0.93` for Pass with compiler warnings, `0.15` for clean compile-only failures, and `0.00` for compile fail / crash / timeout / truncation / unclosed `<channel|>` — mechanically asserting `r_pass > mean(r) > r_fail` across 100% of mixed groups under `advantage_method: z_norm`.
   - **Exact Halo 1.3.0 Recipe** (`projects/gemma_decompile/configs/halo/offline_grpo_v45_curated_e4b_lora.yaml`): `gemma4-text-thinking-on.jinja` (`force_chat_template: true`), `loss_type: grpo` (sequence-length `1/L` normalization eliminating DAPO negative-length bias), `kl_beta: 0.05`, `initial_min_log_prob: -0.5`, `min_log_prob: -1.8`, `learning_rate: 1.0e-5` (cosine, 8 warmup steps), `lora_r: 64`, `lora_alpha: 128` across 7 linear projections (`q/k/v/o/gate/up/down_proj`, 258 tensors), 1.0 epoch (**358 steps**, `checkpoint-358`) on `1x H200`.
2. **Activation-Aware Single-Pass Parallel GPTQ BF16 LoRA Merge (`merge_lora_gptq_bf16.py --mode parallel`)**:
   - Standard round-to-nearest BF16 merging (`Simple BF16`) zeroes out **77.92%** of sub-ULP FP32 LoRA updates (`rms_delta = 2.22e-5` vs BF16 ULP `~1.2e-4`).
   - Using 64 Thinking-ON calibration trajectories (`max_calib_tokens=4096`, `blocksize=128`, `damp_percent=0.01`), Parallel GPTQ Cholesky error diffusion diffuses BF16 rounding residuals across remaining columns of each layer's input Hessian `H = X^T X / N + \lambda I`, cutting proxy quadratic error by **88.22%** and 42-layer final logit L2 distortion by **34.57%** (`135.82 → 88.87`) while exporting a **100% standard `bfloat16` HuggingFace checkpoint** (zero custom layers or inference overhead).
   - **Causal BF16 Merge Proof (identical `checkpoint-358`, 3-repeat Modal `1x H200` `c=96`)**: Parallel GPTQ BF16 lifts Macro Pass@1 from **`26.00%` (`Simple BF16`) → `31.02%` (`+5.02 pp`)**, Standard Pass@1 from **`42.28%` → `48.15%` (`+5.87 pp`)**, and Combined Micro Pass@1 from **`39.03%` → `44.72%` (`+5.69 pp`)**.
3. **LPT Fused Evaluation Under 30 Minutes**:
   - Longest-Processing-Time (LPT) scheduling with `concurrency=96`, `--enable-prefix-caching`, and dynamic `max_tokens` clamping evaluates all **6 repeats** (3 Base + 3 Final × 240 tasks = 1,440 compiler-verified generations, `max_tokens=16384`, `max_model_len=24576`) in **`25.03 minutes` (`1,502s`)** on `1x H200`.

## Official Same-Job 3-Repeat Benchmark Results (`HF Job 6b1d18efcc12545d656510b0`)

Measured side-by-side against `google/gemma-4-E4B-it` (both in identical **Thinking-ON** mode, `gemma4-text-thinking-on.jinja`, `temperature=0.0`, `max_model_len=24576`, `max_tokens=16384`, `concurrency=96`, `seeds=[42, 43, 44]`, `clang-18` `CVerifier`, **25.03 min total wall-clock**) on [`johmaru/gemma-decompile-eval`](https://huggingface.co/datasets/johmaru/gemma-decompile-eval) (`standard` N=216 + `hard` N=24):

| Suite | Metric | Base `gemma-4-E4B-it` (Thinking-ON) | `Revenant-E4B-Thinking` | Delta |
|---|---|---:|---:|---:|
| **Macro Suite (0.5/0.5)** | **Pass@1 (Headline)** | 26.93% ± 2.45% *(21.45% Thinking-OFF)* | **28.55% ± 3.01%** | **+1.62 pp** *(+7.10 pp vs OFF)* |
| **Macro Suite (0.5/0.5)** | **Perfect Clean (`r=1.0`)** | 26.00% ± 2.28% | **27.31% ± 2.28%** | **+1.31 pp** |
| **Combined Micro (N=240)** | **Pass@1** | 38.47% ± 1.20% | **43.61% ± 3.94%** | **+5.14 pp (+13.4% rel)** |
| **Combined Micro (N=240)** | **Perfect Clean (`r=1.0`)** | 36.81% ± 1.73% | **42.50% ± 4.10%** | **+5.69 pp (+15.5% rel)** |
| **Standard (N=216)** | **Pass@1 (wins 3/3 seeds; s44=50.46%)** | 41.36% ± 0.96% | **47.38% ± 4.20%** | **+6.02 pp (+14.6% rel)** |
| **Standard (N=216)** | **Perfect Clean (`r=1.0`)** | 39.51% ± 1.87% | **46.30% ± 4.56%** | **+6.79 pp (+17.2% rel)** |
| Standard `-O1 / -O2 / -O3` | Pass@1 (N=72 each) | 46.76% / 38.89% / 38.43% | **55.09% / 44.91% / 42.13%** | **+8.33 / +6.02 / +3.70 pp** |
| Standard / Hard | Zero-Warning Rate | 86.88% / 41.67% | **88.58% / 41.67%** | **+1.70 / 0.00 pp** |
| Standard / Combined Micro | Mean Reward `[0..1]` | 0.8075 / 0.7800 | **0.8208 / 0.7888** | **+0.0133 / +0.0088** |
| Hard (N=24, `-O3`) | Pass@1 (trade-off; `jumptable_fsm` 0→5.56%) | 12.50% ± 4.17% | 9.72% ± 2.41% *(13.89% on Modal)* | -2.78 pp *(+2.78 pp on Modal)* |
| Standard / Hard | Compile Rate (trade-off) | 98.30% / 83.33% | 97.07% / 80.56% | -1.23 / -2.77 pp |
| All Suites | Truncation Rate | 0.00% | **0.00%** | 0.00 pp |

## How to Reproduce

```bash
# Official one-command 3-repeat evaluation (~25.0 min for all 6 repeats on 1x H200 with vLLM; zero-install fallback to transformers+gcc)
python projects/gemma_decompile/scripts/eval_baseline/eval_submission.py \
  --thinking-on \
  --baseline-model google/gemma-4-E4B-it \
  --model johmaru/revenant-e4b-thinking \
  --eval-dataset johmaru/gemma-decompile-eval \
  --seeds 42,43,44 \
  --concurrency 96 \
  --output-dir /tmp/halo_decompile_eval
```

## Limitations & License

- While Standard Pass@1 improves across every optimization level (`+8.33 pp` `-O1`, `+6.02 pp` `-O2`, `+3.70 pp` `-O3`) and 5 of 6 categories (`array_pointer +15.74 pp`, `struct_layout +11.11 pp`, `control_arithmetic +8.33 pp`, `state_machine +5.55 pp`, `hash_checksum +2.78 pp`) and unlocks `hard_jumptable_fsm` (`0.00% → 5.56%`), `standard:bitwise` (`-7.41 pp`) and `hard` aggregate Pass@1 on HF H200 (`12.50% → 9.72%`, vs `11.11% → 13.89%` on Modal H200 due to FA4 BF16 batch-order variance on 24 tasks) show minor trade-offs; `hard_struct_layout` remains at `0.00%`.
- Evaluated on synthetic single-TU / small multi-function x86-64 System V C11 functions rather than full stripped multi-binary executables.
- Derived from `google/gemma-4-E4B-it` and subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
