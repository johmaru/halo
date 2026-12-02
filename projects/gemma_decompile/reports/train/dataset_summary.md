# Halo Training Dataset Build Summary

- Open-Weight Provenance Policy: `permissive_open_weight_only`
- Teacher Model (Primary): `google/gemma-4-26b-a4b-it-maas`
- Teacher Models: `Gemma-4-31B-it-QAT-Q4_0-MTP`, `google/gemma-4-26b-a4b-it-maas`
- Seed Synthesis Provenance (unique funcs): `Gemma-4-31B-it-QAT-Q4_0-MTP`: 28, `google/gemma-4-26b-a4b-it-maas`: 279
- Student Model: `N/A`
- Leak Gate vs Holdout Functions: `96` (`0` leaks)
- Unique Seed Functions: `307` (train=`276`, val=`31`, disjoint=`True`)
- Extracted Tasks: `921`
- Max Prompt Chars / Est Tokens: `37793` / `12661`

## Teacher Provenance Breakdown

| Model | Unique Tasks | Perfect (1.0) | Pass Rate | SFT Selected | Attempts | API Errors | Prompt/Comp Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Gemma-4-31B-it-QAT-Q4_0-MTP` | 33 | 32 | 97.0% | 32 | 37 | 0 | 84,599 / 258,169 |
| `google/gemma-4-26b-a4b-it-maas` | 889 | 616 | 69.3% | 616 | 1643 | 0 | 4,285,760 / 4,803,646 |

## SFT Dataset

- Rows: train=`572`, val=`76`, total=`648`
- Teacher Verified (1.0): `648`
- Reference Fallback: `0` (ratio=`0.0000`, rejected=`0`, enabled=`False`)
- Skipped Tasks (no valid 1.0): `273`

## Category Breakdown

| Category | Total Tasks | SFT Rows | Pass Rate |
|---|---:|---:|---:|
| `train_array_pointer` | 81 | 60 | 74.1% |
| `train_core_zero_warn` | 90 | 74 | 82.2% |
| `train_multi_func_tu` | 150 | 118 | 78.7% |
| `train_simd_vectorized` | 117 | 111 | 94.9% |
| `train_state_machine` | 219 | 100 | 45.7% |
| `train_struct_layout` | 264 | 185 | 70.1% |

## Offline GRPO Dataset

- Group Size `K`: `6`
- Rows (Groups): train=`0`, val=`0`, total=`0`
- Teacher-Anchored Groups (`max(student) < 1.0`): `0`
- Dropped (insufficient samples < K): `0`
- Dropped (`max < 1.0` & no Teacher 1.0 anchor): `0`
- Dropped (zero reward variance): `0`
- Mean Group Reward Spread: `0.0000`

## Environmental GRPO Dataset

- Rows: train=`828`, val=`93`
