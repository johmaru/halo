# Halo Competition Evaluation Summary

- Eval Dataset: `johmaru/gemma-decompile-eval` (`standard` + `hard`)
- Backend: `vllm`, Mode: `Thinking-ON`, Seeds: `[42, 43, 44]`, Temperature: `0.0`

| Model | Suite | Pass@1 (mean ± std) | Perfect Clean (mean ± std) | 0-Warn (mean ± std) | Compile (mean ± std) | Mean Reward (mean ± std) | Trunc (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline` | Standard (216) | 41.36% ± 0.96% | 39.51% ± 1.87% | 86.88% ± 2.94% | 98.30% ± 1.75% | 0.8075 ± 0.0098 | 0.00% |
| `baseline` | Hard (24) | 12.50% ± 4.17% | 12.50% ± 4.17% | 41.67% ± 8.33% | 83.33% ± 4.17% | 0.5326 ± 0.0378 | 0.00% |
| `baseline` | Macro (0.5/0.5) | 26.93% ± 2.45% | 26.00% ± 2.28% | 64.27% ± 5.49% | 90.82% ± 1.32% | 0.6701 ± 0.0143 | 0.00% |
| `baseline` | Micro (240) | 38.47% ± 1.20% | 36.81% ± 1.73% | 82.36% ± 3.39% | 96.81% ± 1.20% | 0.7800 ± 0.0053 | 0.00% |
| `final` | Standard (216) | 47.38% ± 4.20% | 46.30% ± 4.56% | 88.58% ± 1.93% | 97.07% ± 1.49% | 0.8208 ± 0.0178 | 0.00% |
| `final` | Hard (24) | 9.72% ± 2.41% | 8.33% ± 0.00% | 41.67% ± 8.33% | 80.56% ± 6.36% | 0.5007 ± 0.0409 | 0.00% |
| `final` | Macro (0.5/0.5) | 28.55% ± 3.01% | 27.31% ± 2.28% | 65.12% ± 5.10% | 88.81% ± 2.45% | 0.6608 ± 0.0208 | 0.00% |
| `final` | Micro (240) | 43.61% ± 3.94% | 42.50% ± 4.10% | 83.89% ± 2.55% | 95.42% ± 0.72% | 0.7888 ± 0.0158 | 0.00% |

- Total Wall Time (6 repeats + both vLLM startups): 1502s (25.03 min, < 30 min budget)
- HF Job ID: 6b1d18efcc12545d656510b0
