# johmaru/gemma-decompile-halo

Built for the **White Circle Halo Competition** (`ft-gemma` track & `modal` partner track, Team lead: `@johmaru`).

## Overview

Compiler-verified C11 decompilation post-training datasets for **Gemma 4** (`google/gemma-4-E4B-it` and cross-scale ablation `google/gemma-4-26B-A4B-it`), formatted natively for **Halo 1.3.0** (`repo:config` loading).

- **Task**: Reconstruct clean, zero-warning, behaviorally equivalent C11 implementations from stripped x86-64 System V ELF disassembly (`llvm-objdump`) paired with headless NSA Ghidra pseudo-C across `-O1`, `-O2`, and `-O3`.
- **Deterministic Verifier (`CVerifier`)**: Every candidate is compiled as C11 (`-std=c11 -Wall -Wextra -O0`), checked for Ghidra pseudo-C artifacts and safety rules, and executed against multi-case differential unit test harnesses in isolated temporary directories.
- **Zero Holdout Contamination**: Verified against all **96 unique holdout functions** in [`johmaru/gemma-decompile-eval`](https://huggingface.co/datasets/johmaru/gemma-decompile-eval) (72 Standard + 24 Hard) via exact, whitespace-normalized, and alpha-renamed AST/token hashing (**0 leaks**). Train/test splits are strictly disjoint by `func_id` (276 train / 31 test unique seed functions across 307 seeds).
- **Data Generation Provenance**:
  - **Primary winning submission (`offline_grpo_thinking_on_v4_5` &rarr; [`johmaru/revenant-e4b-thinking`](https://huggingface.co/johmaru/revenant-e4b-thinking))**: Pure on-policy **Thinking-ON** rollouts from base `google/gemma-4-E4B-it` (`gemma4-text-thinking-on.jinja`, `skip_special_tokens=False`), combining `410` Gate-1 `K=6` mixed groups (`temperature=0.8`), `57` high-confidence curated `K=16` deep-mined hard groups (`temperature=0.95`, `pass >= 2/16` &amp; clean `<= 6,000` tokens; filtering `297` noisy/unsolved tasks), and `62` `K=1` median-length zero-warning KL retention anchors, scored with sign-guaranteed group-relative rewards `{1.00, 0.98, 0.93, 0.15, 0.00}` (`2,864` train / `373` test expanded trajectories).
  - **Round-2 on-policy ablation (`offline_grpo_thinking_on_v4_6`)**: Fresh `K=6` Thinking-ON rollouts sampled on `4x H200` (Modal) from Phase-1 Revenant v4 (`Pass@6 = 62.87%`).
  - **Fast Thinking-OFF sibling checkpoint (`offline_grpo_v2` &rarr; [`johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged`](https://huggingface.co/johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged))**: Pure on-policy `K=6` Thinking-OFF rollouts from `google/gemma-4-E4B-it` with strict-pass gated rewards `{1.00, 0.95, 0.05, 0.00}`.
  - **Offline task corpus &amp; SFT/STaR/26B ablations**: `google/gemma-4-26b-a4b-it-maas` (Vertex AI MaaS, 279 seed functions), `Gemma-4-31B-it-QAT-Q4_0-MTP` (local `llama.cpp`, 28 seed functions), and `google/gemma-4-26B-A4B-it` (`vLLM` cross-scale `K=6` rollouts).

## Configs &amp; Splits (All 12 Halo-Native Configs)

| Config | Purpose | `train` | `test` | Total |
|---|---|---:|---:|---:|
| **`offline_grpo_thinking_on_v4_5`** | **Primary Winner (`johmaru/revenant-e4b-thinking`): Thinking-ON curated `K=6`/`K=16` + `K=1` KL anchors** | **`529`** | **`68`** | **`597`** |
| `offline_grpo_thinking_on_v4_6` | Round-2 on-policy Thinking-ON GRPO ablation (Modal `4x H200` rollouts from v4) | `516` | `63` | `579` |
| `offline_grpo_thinking_on_v4` | Phase-1 Thinking-ON `K=6` GRPO + `K=1` KL anchors | `472` | `59` | `531` |
| `offline_grpo_thinking_on_v5` | Unfiltered `K=16` Thinking-ON GRPO ablation (`r=32, lr=1.8e-5`) | `591` | `76` | `667` |
| **`offline_grpo_v2`** | **Fast Thinking-OFF Sibling (`johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged`)** | **`369`** | **`52`** | **`421`** |
| `offline_grpo_v3` | Thinking-OFF `loss_type: grpo` + `K=1` KL anchors ablation | `405` | `54` | `459` |
| `offline_grpo` | E4B on-policy `K=6` GRPO v1 (dense reward ablation) | `788` | `91` | `879` |
| `sft_star_e4b` | Format-preserving E4B-native STaR CoT rationalization SFT ablation | `520` | `66` | `586` |
| `sft` | Stage-1 off-policy Teacher SFT ablation | `572` | `76` | `648` |
| `env_grpo` | Prompt + test-harness pool (`-O1/-O2/-O3`, 307 unique functions) | `828` | `93` | `921` |
| `offline_grpo_26b_v2` | Cross-scale 26B-A4B MoE GRPO v2 ablation (mixed + `K=1` KL anchors) | `672` | `88` | `760` |
| `rft_26b` | Cross-scale 26B-A4B MoE purified single-block On-Policy RFT ablation | `401` | `53` | `454` |

## Usage with Halo 1.3.0

```yaml
# Primary Final Submission Recipe (projects/gemma_decompile/configs/halo/offline_grpo_v45_curated_e4b_lora.yaml)
dataset: johmaru/gemma-decompile-halo:offline_grpo_thinking_on_v4_5
```

## License

Dataset code and harnesses are Apache-2.0; synthetic model-generated completions are derived from Gemma 4 models under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
