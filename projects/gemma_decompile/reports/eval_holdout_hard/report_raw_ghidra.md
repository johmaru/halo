# Baseline Evaluation Report

- **Mode:** `raw_ghidra`
- **Model:** `ghidra_headless`
- **Samples:** `24`

## Overall

| Scope | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| overall | 24 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |

## By Optimization Level

| Opt Level | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| O3 | 24 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |

## By Category

| Category | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| hard_jumptable_fsm | 6 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |
| hard_multi_func_tu | 6 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |
| hard_simd_vectorized | 6 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |
| hard_struct_layout | 6 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |

## Status Counts

| Status | Count |
|---|---:|
| `compile_failed` | 24 |

## Length Distribution

| Metric | Min | P50 | P95 | Max | Mean |
|---|---:|---:|---:|---:|---:|
| `prompt_chars` | 4791 | 8234.5 | 15211.2 | 19794 | 9320.8 |
| `completion_chars` | 634 | 2477.5 | 8131.1 | 9301 | 3295.2 |
| `estimated_prompt_tokens` | 1198 | 2059.0 | 3802.8 | 4949 | 2330.6 |
| `estimated_completion_tokens` | 159 | 620.0 | 2033.0 | 2326 | 824.2 |
