# Baseline Evaluation Report

- **Mode:** `reference`
- **Model:** `reference_c`
- **Samples:** `216`

## Overall

| Scope | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| overall | 216 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |

## By Optimization Level

| Opt Level | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| O1 | 72 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |
| O2 | 72 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |
| O3 | 72 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |

## By Category

| Category | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| array_pointer | 36 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |
| bitwise | 36 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |
| control_arithmetic | 36 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |
| hash_checksum | 36 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |
| state_machine | 36 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |
| struct_layout | 36 | 100.0% | 100.0% | 100.0% | 100.0% | 1.0000 |

## Status Counts

| Status | Count |
|---|---:|
| `ok` | 216 |

## Length Distribution

| Metric | Min | P50 | P95 | Max | Mean |
|---|---:|---:|---:|---:|---:|
| `prompt_chars` | 1618 | 3046.0 | 6615.2 | 20485 | 3620.3 |
| `completion_chars` | 160 | 480.5 | 1005.0 | 1524 | 521.3 |
| `estimated_prompt_tokens` | 405 | 762.0 | 1654.5 | 5122 | 905.5 |
| `estimated_completion_tokens` | 40 | 120.5 | 252.0 | 381 | 130.7 |
