# johmaru/gemma-decompile-halo

Built for the **White Circle Halo Competition** (`ft-gemma` track, Team lead: `@johmaru`).

## Overview

Compiler-verified C11 decompilation post-training datasets for **Gemma 4** (`google/gemma-4-E4B-it` and cross-scale ablation `google/gemma-4-26B-A4B-it`), formatted natively for **Halo 1.3.0** (`repo:config` loading).

- **Task**: Reconstruct clean, zero-warning, behaviorally equivalent C11 implementations from stripped x86-64 System V ELF disassembly (`llvm-objdump`) paired with headless NSA Ghidra pseudo-C across `-O1`, `-O2`, and `-O3`.
- **Deterministic Verifier (`CVerifier`)**: Every candidate is compiled as C11 (`-std=c11 -Wall -Wextra -O0`), checked for Ghidra pseudo-C artifacts and safety rules, and executed against multi-case differential unit test harnesses in isolated temporary directories.
- **Zero Holdout Contamination**: Verified against all **96 unique holdout functions** in `johmaru/gemma-decompile-eval` (72 Standard + 24 Hard) via exact, whitespace-normalized, and alpha-renamed AST/token hashing (**0 leaks**). Train/test splits are strictly disjoint by `func_id` (276 train / 31 test unique seed functions across 307 seeds).
- **Data Generation Provenance**:
  - Offline task corpus & Stage-1 SFT ablation: `google/gemma-4-26b-a4b-it-maas` (Vertex AI MaaS, 279 seed functions) and `Gemma-4-31B-it-QAT-Q4_0-MTP` (local `llama.cpp`, 28 seed functions).
  - Final winning model (`offline_grpo_v2`): pure on-policy `K=6` rollouts sampled directly from base `google/gemma-4-E4B-it` (`vLLM 0.32.0`, `temperature=1.0`, Thinking OFF) rescored with strict-pass gated rewards `{1.00, 0.95, 0.05, 0.00}` over mixed groups (`1 <= num_pass <= 5`).
  - Cross-scale 26B-A4B ablations (`offline_grpo_26b_v2`, `rft_26b`): pure on-policy `K=6` rollouts sampled from base `google/gemma-4-26B-A4B-it`.

## Configs & Splits

| Config | Purpose | `train` | `test` | Total |
|---|---|---:|---:|---:|
| `sft` | Stage-1 off-policy SFT ablation | `572` | `76` | `648` |
| `env_grpo` | Prompt + test-harness pool (`-O1/-O2/-O3`) | `828` | `93` | `921` |
| `offline_grpo` | E4B on-policy `K=6` GRPO v1 (dense reward ablation) | `788` | `91` | `879` |
| **`offline_grpo_v2`** | **Winning E4B model: sign-guaranteed strict-pass gated `K=6` mixed groups** | **`369`** | **`52`** | **`421`** |
| `offline_grpo_26b_v2` | Cross-scale 26B-A4B GRPO v2 ablation (mixed + `K=1` KL anchors) | `672` | `88` | `760` |
| `rft_26b` | Cross-scale 26B-A4B purified single-block On-Policy RFT ablation | `401` | `53` | `454` |

## Usage with Halo 1.3.0

```yaml
# Winning E4B Offline GRPO v2 recipe (projects/gemma_decompile/configs/halo/offline_grpo_v2_gemma4_e4b_lora.yaml)
dataset: johmaru/gemma-decompile-halo:offline_grpo_v2
```

## License

Dataset code and harnesses are Apache-2.0; synthetic model-generated completions are derived from Gemma 4 models under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
