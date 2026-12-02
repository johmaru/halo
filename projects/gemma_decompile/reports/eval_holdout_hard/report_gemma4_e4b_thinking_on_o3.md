# Baseline Evaluation Report

- **Mode:** `openai_api`
- **Model:** `Gemma-4-E4B-it-Q8_0`
- **Samples:** `24`

## Overall

| Scope | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| overall | 24 | 70.8% | 20.8% | 100.0% | 0.0% | 0.3917 |

## By Optimization Level

| Opt Level | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| O3 | 24 | 70.8% | 20.8% | 100.0% | 0.0% | 0.3917 |

## By Category

| Category | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| hard_jumptable_fsm | 6 | 83.3% | 33.3% | 100.0% | 0.0% | 0.4250 |
| hard_multi_func_tu | 6 | 50.0% | 0.0% | 100.0% | 0.0% | 0.2250 |
| hard_simd_vectorized | 6 | 100.0% | 50.0% | 100.0% | 0.0% | 0.7250 |
| hard_struct_layout | 6 | 50.0% | 0.0% | 100.0% | 0.0% | 0.1917 |

## Status Counts

| Status | Count |
|---|---:|
| `compile_failed` | 6 |
| `ok` | 9 |
| `runtime_crash` | 7 |
| `runtime_timeout` | 1 |
| `safety_violation` | 1 |

## Length Distribution

| Metric | Min | P50 | P95 | Max | Mean |
|---|---:|---:|---:|---:|---:|
| `prompt_chars` | 4791 | 8234.5 | 15211.2 | 19794 | 9320.8 |
| `completion_chars` | 12315 | 19778.5 | 24189.4 | 38975 | 19814.6 |
| `estimated_prompt_tokens` | 1198 | 2059.0 | 3802.8 | 4949 | 2330.6 |
| `estimated_completion_tokens` | 3079 | 4945.0 | 6047.6 | 9744 | 4954.1 |
| `api_prompt_tokens` | 2270 | 4330.0 | 8135.5 | 10990 | 4874.9 |
| `api_completion_tokens` | 4000 | 6537.0 | 8522.2 | 13207 | 6712.8 |
