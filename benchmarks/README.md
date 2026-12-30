# Raw benchmark data

| File | Contents | Made by |
|---|---|---|
| `baseline.csv` | The lab workload before optimization | `scripts/benchmark_workload.py` |
| `comparison.csv` | Baseline and optimized workload, 10 interleaved batches each | `scripts/benchmark_workload.py --against m1-baseline` |
| `llm_http.csv` | The inference engine and llama.cpp under the same HTTP load | `scripts/benchmark_llm.py` |
| `ablation.csv` | The engine with one feature removed at a time, 5 rounds with a control | `scripts/ablation.py` |
| `long_prompts.csv` | Long prompts before and after attention was grouped by cache block | `scripts/benchmark_long_prompts.py --against <revision>` |
| `quality.csv` | Answers from int8 and full-precision weights, with a blind judge's verdicts | `scripts/judge_quality.py` (calls the OpenAI API) |

These are local measurements on [one machine](../reports/environment.md), not standardized results.
`scripts/benchmark.py` load-tests `/predict` and writes to `reports/`, which git ignores.
