# Baseline Evaluation Report

- **Mode:** `openai_api`
- **Model:** `Gemma-4-E4B-it-Q8_0`
- **Samples:** `24`

## Overall

| Scope | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| overall | 24 | 87.5% | 50.0% | 100.0% | 8.3% | 0.5396 |

## By Optimization Level

| Opt Level | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| O3 | 24 | 87.5% | 50.0% | 100.0% | 8.3% | 0.5396 |

## By Category

| Category | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| hard_jumptable_fsm | 6 | 100.0% | 16.7% | 100.0% | 0.0% | 0.5583 |
| hard_multi_func_tu | 6 | 100.0% | 83.3% | 100.0% | 16.7% | 0.5750 |
| hard_simd_vectorized | 6 | 83.3% | 83.3% | 100.0% | 16.7% | 0.7000 |
| hard_struct_layout | 6 | 66.7% | 16.7% | 100.0% | 0.0% | 0.3250 |

## Status Counts

| Status | Count |
|---|---:|
| `compile_failed` | 2 |
| `ok` | 12 |
| `runtime_crash` | 8 |
| `runtime_timeout` | 1 |
| `safety_violation` | 1 |

## Length Distribution

| Metric | Min | P50 | P95 | Max | Mean |
|---|---:|---:|---:|---:|---:|
| `prompt_chars` | 4791 | 8234.5 | 15211.2 | 19794 | 9320.8 |
| `completion_chars` | 4548 | 9225.5 | 17156.0 | 20431 | 9843.8 |
| `estimated_prompt_tokens` | 1198 | 2059.0 | 3802.8 | 4949 | 2330.6 |
| `estimated_completion_tokens` | 1137 | 2307.0 | 4289.3 | 5108 | 2461.3 |
| `api_prompt_tokens` | 2268 | 4328.0 | 8133.5 | 10988 | 4872.9 |
| `api_completion_tokens` | 1380 | 2799.5 | 5323.6 | 5865 | 3026.8 |
