# Baseline Evaluation Report

- **Mode:** `openai_api`
- **Model:** `Gemma-4-31B-it-QAT-Q4_0-MTP`
- **Samples:** `72`

## Overall

| Scope | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| overall | 72 | 98.6% | 95.8% | 100.0% | 86.1% | 0.9531 |

## By Optimization Level

| Opt Level | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| O3 | 72 | 98.6% | 95.8% | 100.0% | 86.1% | 0.9531 |

## By Category

| Category | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| array_pointer | 12 | 100.0% | 100.0% | 100.0% | 91.7% | 0.9750 |
| bitwise | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |
| control_arithmetic | 12 | 100.0% | 91.7% | 100.0% | 75.0% | 0.9142 |
| hash_checksum | 12 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |
| state_machine | 12 | 91.7% | 83.3% | 100.0% | 83.3% | 0.9042 |
| struct_layout | 12 | 100.0% | 100.0% | 100.0% | 66.7% | 0.9250 |

## Status Counts

| Status | Count |
|---|---:|
| `ok` | 71 |
| `safety_violation` | 1 |

## Length Distribution

| Metric | Min | P50 | P95 | Max | Mean |
|---|---:|---:|---:|---:|---:|
| `prompt_chars` | 1618 | 3444.5 | 6894.3 | 20485 | 4013.8 |
| `completion_chars` | 1993 | 10161.5 | 18129.6 | 22934 | 10874.4 |
| `estimated_prompt_tokens` | 405 | 861.5 | 1724.0 | 5122 | 1003.8 |
| `estimated_completion_tokens` | 499 | 2540.5 | 4532.4 | 5734 | 2719.0 |
| `api_prompt_tokens` | 581 | 1657.5 | 3593.0 | 12191 | 1958.4 |
| `api_completion_tokens` | 707 | 4133.5 | 7751.8 | 9726 | 4546.4 |
