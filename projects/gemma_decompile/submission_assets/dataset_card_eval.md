# johmaru/gemma-decompile-eval

Built for the **White Circle Halo Competition** (`ft-gemma` track, Team lead: `@johmaru`).

## Overview

Held-out compiler-verified C11 decompilation benchmark for evaluating **Gemma 4** models on stripped x86-64 System V assembly (`llvm-objdump`) + headless NSA Ghidra pseudo-C.

- **Zero Training Overlap**: Strictly disjoint from `johmaru/gemma-decompile-halo` across all **96 unique holdout functions** (72 Standard + 24 Hard), verified by exact, whitespace-normalized, and alpha-renamed source hashing (**0 leaks**).
- **Execution Verification**: Each row carries its reference signature, optional `shared_header`, standalone C11 `test_harness`, and `expected_tests` count for deterministic compile + runtime equivalence checking via `CVerifier`.
- **Categories**:
  - `standard` (72 funcs × `-O1/-O2/-O3` = 216 tasks): `array_pointer`, `bitwise`, `control_arithmetic`, `hash_checksum`, `state_machine`, `struct_layout`.
  - `hard` (24 funcs × `-O3` = 24 tasks): `hard_jumptable_fsm`, `hard_multi_func_tu`, `hard_simd_vectorized`, `hard_struct_layout`.

## Configs

| Config | Rows (`test`) | Unique Functions | Optimization Levels |
|---|---:|---:|---|
| `standard` | `216` | `72` | `O1, O2, O3` |
| `hard` | `24` | `24` | `O3` |

## Usage

```python
from datasets import load_dataset

std_ds = load_dataset("johmaru/gemma-decompile-eval", "standard", split="test")
hard_ds = load_dataset("johmaru/gemma-decompile-eval", "hard", split="test")
```

To reproduce the official 3-repeat competition evaluation:

```bash
python projects/gemma_decompile/scripts/eval_baseline/eval_submission.py \
  --baseline-model google/gemma-4-E4B-it \
  --model johmaru/gemma4-e4b-decompile-grpo-v2-a05-merged \
  --eval-dataset johmaru/gemma-decompile-eval \
  --seeds 42,43,44 \
  --output-dir /tmp/halo_decompile_eval
```
