# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it` (cross-scale ablation: `google/gemma-4-26B-A4B-it`)
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: none
- Team lead: `@johmaru`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `google/gemma-4-E4B-it` with Halo 1.3.0 (`offline_grpo_v2_gemma4_e4b_lora.yaml`, `projects/gemma_decompile/`) to decompile stripped x86-64 assembly (`-O1/-O2/-O3`) and Ghidra pseudo-C into clean, compiler-verified, behaviorally equivalent C11. Off-policy SFT regressed `-O2` accuracy and caused greedy comment loops by erasing the base model's natural pre-fence analysis, while dense-reward offline GRPO leaked positive advantages to partial-pass failures. Using **Sign-Guaranteed On-Policy Offline GRPO v2** (on-policy `K=6` rollouts from base E4B, strict-pass gated rewards `{1.00, 0.95, 0.05, 0.00}`, `z_norm`, `kl_beta=0.05`, `min_log_prob=-1.8`, `learning_rate=1.5e-5`, 277 steps, and FP32-accumulated half-scale LoRA merge `alpha=64/r=64`) raises execution-verified Pass@1 and Perfect Clean Pass@1 across all optimization levels and both Standard and Hard suites with 0% truncation, with zero modifications to core Halo.

## Result

Headline metric: **Macro Suite Pass@1 (0.5 * Standard + 0.5 * Hard)**: **`21.45%` -> `26.62%`** (**+5.17 pp**).  
Conditions: `1x H200`, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (`clang-18`), BF16, Thinking-OFF (`gemma4-text-thinking-toggle.jinja`), `temperature=0.0`, `max_model_len=24576`, `max_tokens=8192`, `concurrency=32`, `seeds=[42, 43, 44]` (`repeats=3`), `johmaru/gemma-decompile-eval` (`standard` N=216 + `hard` N=24).

- Macro Suite Pass@1 (0.5 * Standard + 0.5 * Hard): `21.45%` -> `26.62%` (wins 3/3 seeds)
- Combined Micro Pass@1 (N=240): `36.39%` -> `40.14%` (wins 3/3 seeds)
- Standard Pass@1 (N=216): `40.12%` -> `43.52%` (`O1` `44.44%` -> `49.07%`, `O2` `38.43%` -> `40.28%`, `O3` `37.50%` -> `41.20%`)
- Hard Pass@1 (N=24): `2.78%` -> `9.72%` (`hard_simd_vectorized` `5.56%` -> `33.33%`)
- Macro Perfect Clean Pass@1 (`reward=1.0`, 0-warn, Ghidra-clean): `19.91%` -> `24.38%` (Standard `37.04%` -> `40.43%`, Hard `2.78%` -> `8.33%`, Micro `33.61%` -> `37.22%`)
- Zero-Warning Rate: Macro `55.63%` -> `56.10%` (Standard `77.93%` -> `77.47%`, Hard `33.33%` -> `34.72%`)
- Mean Reward: Micro `0.7315` -> `0.7410`, Standard `0.7572` -> `0.7709`, Hard `0.5007` -> `0.4715`, Macro `0.6289` -> `0.6212`
- Compile Rate (trade-off): Standard `95.52%` -> `93.67%`, Hard `77.78%` -> `69.44%`, Micro `93.75%` -> `91.25%`
- Category regressions (trade-off): Standard `array_pointer` `41.67%` -> `37.96%`, `state_machine` `29.63%` -> `26.85%`; Truncation Rate `0.0%` -> `0.0%`

## How to reproduce

```bash
python projects/gemma_decompile/scripts/eval_baseline/eval_submission.py --baseline-model google/gemma-4-E4B-it --model johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged --eval-dataset johmaru/gemma-decompile-eval --seeds 42,43,44 --output-dir /tmp/halo_decompile_eval
```

Needs `1` GPU (`H200`), takes `25.8` minutes for all 6 repeats (3 Base + 3 Final; ~11.5 minutes per model) with `vllm`, and falls back zero-install to `transformers` + `gcc` on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## What it builds on

- `google/gemma-4-E4B-it` and `google/gemma-4-26B-A4B-it` (Google DeepMind, Gemma Terms of Use)
- `whitecircle/halo` 1.3.0 (Apache-2.0) and `vLLM` (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, Apache-2.0)
- NSA Ghidra (Apache-2.0) and LLVM Clang 18 / GNU GCC (Apache-2.0-with-LLVM-exception / GPL-3.0)

## Limits

- Strict-pass gating trades raw compile rate (`-1.85 pp` Standard, `-8.33 pp` Hard) and minor `array_pointer` / `state_machine` dips for Pass@1 gains; `hard_jumptable_fsm` and `hard_struct_layout` stay at `0.00%` on E4B.
- Evaluated on synthetic x86-64 System V C11 functions rather than full stripped binaries; 26B-A4B sparse MoE ablations (74.07% Base) showed DAPO negative-length asymmetry and router churn rather than net gains.

## Acknowledgment

- Rules read and accepted by: `@johmaru`, 2026-12-03
