# Baseline Evaluation Report

- **Mode:** `reference`
- **Model:** `reference_c`
- **Samples:** `24`

## Overall

| Scope | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| overall | 24 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |

## By Optimization Level

| Opt Level | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| O3 | 24 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |

## By Category

| Category | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| hard_jumptable_fsm | 6 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |
| hard_multi_func_tu | 6 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |
| hard_simd_vectorized | 6 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |
| hard_struct_layout | 6 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |

## Status Counts

| Status | Count |
|---|---:|
| `ok` | 24 |

## Length Distribution

| Metric | Min | P50 | P95 | Max | Mean |
|---|---:|---:|---:|---:|---:|
| `prompt_chars` | 4791 | 8234.5 | 15211.2 | 19794 | 9320.8 |
| `completion_chars` | 385 | 1595.5 | 3229.7 | 4660 | 1704.5 |
| `estimated_prompt_tokens` | 1198 | 2059.0 | 3802.8 | 4949 | 2330.6 |
| `estimated_completion_tokens` | 97 | 399.5 | 807.8 | 1165 | 426.5 |
