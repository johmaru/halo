# Baseline Evaluation Report

- **Mode:** `raw_ghidra`
- **Model:** `ghidra_headless`
- **Samples:** `216`

## Overall

| Scope | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| overall | 216 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |

## By Optimization Level

| Opt Level | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| O1 | 72 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |
| O2 | 72 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |
| O3 | 72 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |

## By Category

| Category | N | Compile Rate | 0-Warn Rate | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| array_pointer | 36 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |
| bitwise | 36 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |
| control_arithmetic | 36 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |
| hash_checksum | 36 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |
| state_machine | 36 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |
| struct_layout | 36 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0000 |

## Status Counts

| Status | Count |
|---|---:|
| `compile_failed` | 216 |

## Length Distribution

| Metric | Min | P50 | P95 | Max | Mean |
|---|---:|---:|---:|---:|---:|
| `prompt_chars` | 1618 | 3046.0 | 6615.2 | 20485 | 3620.3 |
| `completion_chars` | 144 | 720.0 | 2102.2 | 6972 | 926.3 |
| `estimated_prompt_tokens` | 405 | 762.0 | 1654.5 | 5122 | 905.5 |
| `estimated_completion_tokens` | 36 | 180.0 | 526.2 | 1743 | 231.9 |
