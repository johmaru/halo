# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-E4B-it` (final checkpoint: `johmaru/revenant-e4b-thinking`; fast Thinking-OFF companion: `johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged`; cross-scale ablation: `google/gemma-4-26B-A4B-it`)
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: `modal` (App ID `ap-7U17uPFiVMN768dRK8RPSR`, `7.56` completed `H200` GPU-hours across `20` containerized runs)
- Team lead: `@johmaru`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `google/gemma-4-E4B-it` with unmodified Halo 1.3.0 (`offline_grpo_v45_curated_e4b_lora.yaml`, `projects/gemma_decompile/`) to decompile stripped x86-64 assembly (`-O1/-O2/-O3`) and Ghidra pseudo-C into clean, compiler-verified C11. Off-policy SFT collapsed pre-fence reasoning into greedy comment loops, dense-reward GRPO leaked positive advantage to partial-pass failures, and standard round-to-nearest BF16 LoRA merging (`Simple BF16`) zeroed out **77.92%** of sub-ULP FP32 LoRA updates. **Revenant-E4B-Thinking** combines: (1) **Thinking-ON Sign-Guaranteed Offline GRPO v4.5-curated** (`gemma4-text-thinking-on.jinja`, `johmaru/gemma-decompile-halo:offline_grpo_thinking_on_v4_5` with `529` train / `68` test groups = `410` `K=6` mixed + `57` high-confidence `K=16` hard + `62` `K=1` zero-warning KL retention anchors, group-relative rewards `{1.00, 0.98, 0.93, 0.15, 0.00}`, `loss_type: grpo`, `z_norm`, `kl_beta=0.05`, `min_log_prob=-1.8`, `learning_rate=1.0e-5`, `lora_r=64`, `lora_alpha=128`, `358` steps) and (2) **Single-Pass Activation-Aware Parallel GPTQ Cholesky BF16 Merging** (`merge_lora_gptq_bf16.py --mode parallel`, `258/258` tensors, cutting proxy error by `88.22%` and 42-layer logit L2 by `34.57%`, which causally lifts identical-checkpoint Modal 3-repeat Macro Pass@1 from `26.00%` [`Simple BF16`] to `31.02%`).

## Result

Headline metric: **Macro Suite Pass@1 (0.5 * Standard + 0.5 * Hard)**: **`26.93%` -> `28.55%`** (official HF `1x H200` same-job 3-repeat, `25.03` min; **`27.08%` -> `31.02%`** on Modal `1x H200`; Thinking-OFF companion `21.45%` -> `26.62%`).  
Conditions: `1x H200` (HF Job `6b1d18efcc12545d656510b0`), `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (`clang-18`), BF16, Thinking-ON (`gemma4-text-thinking-on.jinja`), `temperature=0.0`, `max_model_len=24576`, `max_tokens=16384`, `concurrency=96`, `seeds=[42, 43, 44]` (`repeats=3`), `johmaru/gemma-decompile-eval` (`standard` N=216 + `hard` N=24).

- Macro Suite Pass@1 (0.5 * Standard + 0.5 * Hard): `26.93%` -> `28.55%` (Perfect Clean: `26.00%` -> `27.31%`)
- Combined Micro Pass@1 (N=240): `38.47%` -> `43.61%` (Perfect Clean: `36.81%` -> `42.50%`; Mean Reward: `0.7800` -> `0.7888`)
- Standard Pass@1 (N=216, wins 3/3 seeds): `41.36%` -> `47.38%` (Perfect Clean: `39.51%` -> `46.30%`; `O1` `46.76%` -> `55.09%`, `O2` `38.89%` -> `44.91%`, `O3` `38.43%` -> `42.13%`; Mean Reward: `0.8075` -> `0.8208`)
- Standard categories: `array_pointer` `36.11%` -> `51.85%`, `struct_layout` `51.85%` -> `62.96%`, `control_arithmetic` `37.04%` -> `45.37%`, `state_machine` `23.15%` -> `28.70%`, `hash_checksum` `38.89%` -> `41.67%`; `bitwise` `61.11%` -> `53.70%`
- Hard Pass@1 (N=24, trade-off): `12.50%` -> `9.72%` (`jumptable_fsm` `0.00%` -> `5.56%`, `simd_vectorized` `27.78%` -> `22.22%`, `multi_func_tu` `22.22%` -> `11.11%`, `struct_layout` `0.00%` -> `0.00%`; Perfect Clean `12.50%` -> `8.33%`; Mean Reward `0.5326` -> `0.5007`; Macro Mean Reward `0.6701` -> `0.6608`)
- Zero-Warning / Compile / Truncation: Zero-Warning Macro `64.27%` -> `65.12%` (Std `86.88%` -> `88.58%`, Hard `41.67%` -> `41.67%`, Micro `82.36%` -> `83.89%`); Compile Std `98.30%` -> `97.07%`, Hard `83.33%` -> `80.56%`, Micro `96.81%` -> `95.42%`, Macro `90.82%` -> `88.81%`; Truncation `0.00%` -> `0.00%`

## How to reproduce

```bash
python projects/gemma_decompile/scripts/eval_baseline/eval_submission.py --thinking-on --baseline-model google/gemma-4-E4B-it --model johmaru/revenant-e4b-thinking --eval-dataset johmaru/gemma-decompile-eval --seeds 42,43,44 --concurrency 96 --output-dir /tmp/halo_decompile_eval
```

Needs `1` GPU (`H200`), takes `25.03` minutes for all 6 repeats (`1502` seconds) with `vllm`, and falls back zero-install to `transformers` + `gcc` on `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## What it builds on

- `google/gemma-4-E4B-it` and `google/gemma-4-26B-A4B-it` (Google DeepMind, Gemma Terms of Use)
- `whitecircle/halo` 1.3.0 (Apache-2.0) and `vLLM` (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, Apache-2.0)
- NSA Ghidra (Apache-2.0) and LLVM Clang 18 / GNU GCC (Apache-2.0-with-LLVM-exception / GPL-3.0)

## Limits

- Trades `standard:bitwise` (`61.11%` -> `53.70%`), raw compile rate (`98.30%` -> `97.07%` Std, `83.33%` -> `80.56%` Hard), and HF H200 Hard aggregate Pass@1 (`12.50%` -> `9.72%`, vs `27.08%` -> `31.02%` Macro on Modal H200) for `+6.02 pp` Standard and `+5.14 pp` Micro Pass@1 gains; `hard_struct_layout` stays at `0.00%`.
- Evaluated on synthetic x86-64 System V C11 functions rather than full stripped executables; double-GPTQ on Round-2 BF16 bases and 26B-A4B MoE ablations did not beat single-pass E4B GPTQ / 26B Base.

## Acknowledgment

- Rules read and accepted by: `@johmaru`, 2026-12-03
