# Baseline Evaluation Report

- **Mode:** `openai_api`
- **Model:** `Gemma-4-E4B-it-Q8_0`
- **Samples:** `72`

## Overall

| Scope | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| overall | 72 | 90.3% | 81.9% | 100.0% | 38.9% | 0.7497 |

## By Optimization Level

| Opt Level | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| O3 | 72 | 90.3% | 81.9% | 100.0% | 38.9% | 0.7497 |

## By Category

| Category | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| array_pointer | 12 | 83.3% | 75.0% | 100.0% | 25.0% | 0.7067 |
| bitwise | 12 | 100.0% | 91.7% | 100.0% | 75.0% | 0.9083 |
| control_arithmetic | 12 | 91.7% | 91.7% | 100.0% | 33.3% | 0.7386 |
| hash_checksum | 12 | 91.7% | 83.3% | 100.0% | 25.0% | 0.6333 |
| state_machine | 12 | 83.3% | 66.7% | 100.0% | 25.0% | 0.7007 |
| struct_layout | 12 | 91.7% | 83.3% | 100.0% | 50.0% | 0.8104 |

## Status Counts

| Status | Count |
|---|---:|
| `compile_failed` | 4 |
| `ok` | 64 |
| `runtime_crash` | 1 |
| `safety_violation` | 3 |

## Length Distribution

| Metric | Min | P50 | P95 | Max | Mean |
|---|---:|---:|---:|---:|---:|
| `prompt_chars` | 2168 | 3994.5 | 7444.3 | 21035 | 4563.8 |
| `completion_chars` | 3436 | 13886.0 | 21323.3 | 26022 | 13589.8 |
| `estimated_prompt_tokens` | 542 | 999.0 | 1861.4 | 5259 | 1141.3 |
| `estimated_completion_tokens` | 859 | 3471.5 | 5331.5 | 6506 | 3397.8 |
| `api_prompt_tokens` | 763 | 1839.5 | 3775.0 | 12373 | 2140.4 |
| `api_completion_tokens` | 1150 | 4920.5 | 7330.9 | 8992 | 4881.2 |
