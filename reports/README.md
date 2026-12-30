# Lab evidence by task

| Task | Evidence |
|---|---|
| M1-01 Project structure | Repository layout, [README](../README.md) |
| M1-02 Machine baseline | [environment.md](environment.md) |
| M1-03 Workload | [`app/workload.py`](../app/workload.py) |
| M1-04 Unit tests | [`tests/test_workload.py`](../tests/test_workload.py) |
| M1-05 API | [`app/main.py`](../app/main.py) |
| M1-06 Debugging | [debugging-note.md](debugging-note.md). The check it describes has since moved to `app/workload.py` |
| M1-08 Self-review | README commands, clean history |
| M1-09 Profile | [profile-baseline.txt](profile-baseline.txt); top functions are discussed in [optimization-hypothesis.md](optimization-hypothesis.md) |
| M1-10 Benchmark | [`baseline.csv`](../benchmarks/baseline.csv) |
| M1-11 Metrics | [`summarize_benchmark.py`](../scripts/summarize_benchmark.py), [baseline-summary.md](baseline-summary.md) |
| M1-12 Resources | [resource-observations.md](resource-observations.md) |
| M1-14 Baseline checkpoint | Git tag `m1-baseline` |
| M1-15 to M1-17 C++ | [`cpp/`](../cpp/README.md) |
| M1-18 Concurrency | [concurrency-note.md](concurrency-note.md) |
| M1-21 Hypothesis | [optimization-hypothesis.md](optimization-hypothesis.md), committed before the change |
| M1-22, M1-23 Optimization | [`comparison.csv`](../benchmarks/comparison.csv), [comparison-summary.md](comparison-summary.md) |
| M1-24 Failure and load checks | [`tests/test_failure_modes.py`](../tests/test_failure_modes.py), [`tests/test_llm_api.py`](../tests/test_llm_api.py) |
| M1-25 Investigation | [performance-investigation.md](performance-investigation.md) |
| M1-27 Reproducible repo | [`requirements-lock.txt`](../requirements-lock.txt), README |
| Beyond the tracker | [engine.md](engine.md), [impact.html](impact.html) (what each change was worth; download it and open it in a browser) |

Open, because the tracker requires them to be done personally and without AI: **M1-07, M1-13, M1-19, M1-26**
(DSA practice), **M1-20** (C++ checkpoint from memory) and **M1-28** (final test).
