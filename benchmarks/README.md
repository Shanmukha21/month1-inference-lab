# Raw benchmark data

| File | Contents | Made by |
|---|---|---|
| `baseline.csv` | The lab workload before optimization | `scripts/benchmark_workload.py` |
| `comparison.csv` | Baseline and optimized workload, 10 interleaved batches each | `scripts/benchmark_workload.py --against m1-baseline` |
| `llm_http.csv` | The inference engine and llama.cpp under the same HTTP load | `scripts/benchmark_llm.py` |

These are local measurements on [one machine](../reports/environment.md), not standardized results.
`scripts/benchmark.py` load-tests `/predict` and writes to `reports/`, which git ignores.
