# Halo Competition Evaluation Summary

- Eval Dataset: `johmaru/gemma-decompile-eval` (`standard` + `hard`)
- Backend: `vllm`, Mode: `Thinking-ON`, Seeds: `[42, 43, 44]`, Temperature: `0.0`

| Model | Suite | Pass@1 (mean ± std) | Perfect Clean (mean ± std) | 0-Warn (mean ± std) | Compile (mean ± std) | Mean Reward (mean ± std) | Trunc (mean) |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline` | Standard (216) | 41.05% ± 0.27% | 38.73% ± 1.41% | 85.80% ± 3.60% | 99.38% ± 0.27% | 0.8083 ± 0.0050 | 0.00% |
| `baseline` | Hard (24) | 12.50% ± 0.00% | 8.33% ± 0.00% | 37.50% ± 8.33% | 83.33% ± 4.17% | 0.5243 ± 0.0194 | 0.00% |
| `baseline` | Macro (0.5/0.5) | 26.77% ± 0.13% | 23.53% ± 0.71% | 61.65% ± 4.94% | 91.36% ± 2.09% | 0.6663 ± 0.0112 | 0.00% |
| `baseline` | Micro (240) | 38.19% ± 0.24% | 35.69% ± 1.27% | 80.97% ± 3.54% | 97.78% ± 0.48% | 0.7799 ± 0.0057 | 0.00% |
| `final` | Standard (216) | 44.14% ± 3.47% | 43.21% ± 3.88% | 88.43% ± 2.02% | 96.91% ± 2.71% | 0.8103 ± 0.0214 | 0.00% |
| `final` | Hard (24) | 11.11% ± 6.36% | 8.33% ± 7.22% | 48.61% ± 6.36% | 88.89% ± 2.41% | 0.5771 ± 0.0220 | 0.00% |
| `final` | Macro (0.5/0.5) | 27.62% ± 1.64% | 25.77% ± 1.67% | 68.52% ± 2.31% | 92.90% ± 1.47% | 0.6937 ± 0.0143 | 0.00% |
| `final` | Micro (240) | 40.83% ± 2.53% | 39.72% ± 2.77% | 84.44% ± 1.27% | 96.11% ± 2.37% | 0.7870 ± 0.0191 | 0.00% |

- Total Wall Time (6 repeats + both vLLM startups): 1508s (25.13 min, < 30 min budget)
- HF Job ID: 6b1c122b83f78225c49c7e5a
