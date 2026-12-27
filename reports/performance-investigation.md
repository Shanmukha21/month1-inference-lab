# Performance investigation: the deterministic workload (M1-23, M1-25)

**Result.** Moving repeated work out of the loop cut p50 latency by 28% (0.656 to 0.471 ms) and p95 by
26% (0.688 to 0.507 ms). Output is bit-identical. The hypothesis predicted at least 15% on p50, so it holds.

## Setup

AMD Ryzen 7 5800HS, Windows 11, CPython 3.13.7, "Turbo" power plan, on a laptop in normal use. Full details are
in [environment.md](environment.md). The workload is `deterministic_mix` with 4 values, 2000 iterations and
seed 42, called in-process with no HTTP.

## Hypothesis

[Written before the change](optimization-hypothesis.md). The profile put most of the time in the function's own
bytecode rather than in `sin`, `cos` or hashing, and the loop recomputed values that never change.

## Method

`python scripts/benchmark_workload.py --out benchmarks/comparison.csv --against m1-baseline --batches 10`

- The baseline is `app/workload.py` as it stood at the `m1-baseline` tag, loaded from git.
- 10 batches per version, each with 50 unrecorded warm-up calls and 200 timed calls (`time.perf_counter`).
- Versions alternate in one process and swap order every batch, so slow drift affects both.
- The script stops if the versions return different results.

## Results

2000 timed calls per version, no errors. Every batch is in [comparison-summary.md](comparison-summary.md), which
is generated from the raw CSV.

| | p50 ms | p95 ms | mean ms | calls/s |
|---|--:|--:|--:|--:|
| baseline | 0.6562 | 0.6878 | 0.6552 | 1522 |
| optimized | 0.4706 | 0.5074 | 0.4733 | 2105 |
| change | -28% | -26% | -28% | +38% |

**Is it larger than the noise?** Yes. Per-batch p50 ranged from 0.635 to 0.664 ms for the baseline and from 0.454
to 0.484 ms for the optimized version, so the ranges do not overlap. That check mattered: in the separate
[baseline run](baseline-summary.md) one of three batches of identical code was about 40% slower than the others,
which is more than the effect being measured. Two back-to-back runs could have shown anything.

**Is the output the same?** Yes. Five golden values recorded from the original commit are in
`tests/test_workload.py`. A one-off comparison on 699 random inputs, across block boundaries and vector sizes 1 to
256, also matched exactly.

## Limitations

- One machine, one Python version, one input size. The gain comes from interpreter overhead, so other Python
  versions will differ.
- CPU frequency was not pinned and background programs were running.
- These are in-process timings. An HTTP client sees a smaller relative gain, because the HTTP overhead is unchanged.

## Next experiment

After the change the profile still puts most time in the loop's own bytecode
([profile-optimized.txt](profile-optimized.txt)), so more Python tuning has little left to win. The larger step is
to run the loop as native code, which the inference engine in [`engine/`](../engine) does for a real model.
