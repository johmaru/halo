# Holdout Suite Baseline Summary

- **Model:** `Gemma-4-E4B-it-Q8_0`
- **Tag:** `thinking_off`
- **Opt Levels:** `O3`

| Suite | N | Compile | 0-Warn | Ghidra-Clean | Re-exec (Pass@1) | Mean Reward | API Errors | Prompt Tok (P50/Max) | Comp Tok (P50/Max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard (O3) | 72 | 91.7% | 68.1% | 100.0% | 40.3% | 0.7350 | 0 | 1837.5/12371 | 1813.5/4690 |
| Hard (O3) | 24 | 87.5% | 50.0% | 100.0% | 8.3% | 0.5396 | 0 | 4328.0/10988 | 2799.5/5865 |
