# Baseline Evaluation Report

- **Mode:** `openai_api`
- **Model:** `Gemma-4-E4B-it-Q8_0`
- **Samples:** `72`

## Overall

| Scope | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| overall | 72 | 91.7% | 68.1% | 100.0% | 40.3% | 0.7350 |

## By Optimization Level

| Opt Level | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| O3 | 72 | 91.7% | 68.1% | 100.0% | 40.3% | 0.7350 |

## By Category

| Category | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| array_pointer | 12 | 83.3% | 58.3% | 100.0% | 25.0% | 0.5958 |
| bitwise | 12 | 100.0% | 100.0% | 100.0% | 83.3% | 0.9375 |
| control_arithmetic | 12 | 91.7% | 83.3% | 100.0% | 50.0% | 0.8406 |
| hash_checksum | 12 | 91.7% | 58.3% | 100.0% | 41.7% | 0.6708 |
| state_machine | 12 | 100.0% | 58.3% | 100.0% | 16.7% | 0.7569 |
| struct_layout | 12 | 83.3% | 50.0% | 100.0% | 25.0% | 0.6083 |

## Status Counts

| Status | Count |
|---|---:|
| `compile_failed` | 6 |
| `ok` | 61 |
| `runtime_crash` | 4 |
| `runtime_timeout` | 1 |

## Length Distribution

| Metric | Min | P50 | P95 | Max | Mean |
|---|---:|---:|---:|---:|---:|
| `prompt_chars` | 2168 | 3994.5 | 7444.3 | 21035 | 4563.8 |
| `completion_chars` | 1472 | 5482.5 | 10736.5 | 14843 | 6084.1 |
| `estimated_prompt_tokens` | 542 | 999.0 | 1861.4 | 5259 | 1141.3 |
| `estimated_completion_tokens` | 368 | 1371.0 | 2684.3 | 3711 | 1521.4 |
| `api_prompt_tokens` | 761 | 1837.5 | 3773.0 | 12371 | 2138.4 |
| `api_completion_tokens` | 447 | 1813.5 | 3265.3 | 4690 | 1967.4 |
