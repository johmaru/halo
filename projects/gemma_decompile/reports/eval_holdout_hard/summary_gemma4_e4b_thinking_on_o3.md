# Holdout Suite Baseline Summary

- **Model:** `Gemma-4-E4B-it-Q8_0`
- **Tag:** `thinking_on`
- **Opt Levels:** `O3`

| Suite | N | Compile | 0-Warn | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward | API Errors | Prompt Tok (P50/Max) | Comp Tok (P50/Max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard (O3) | 72 | 90.3% | 81.9% | 100.0% | 38.9% | 0.7497 | 0 | 1839.5/12373 | 4920.5/8992 |
| Hard (O3) | 24 | 70.8% | 20.8% | 100.0% | 0.0% | 0.3917 | 0 | 4330.0/10990 | 6537.0/13207 |
