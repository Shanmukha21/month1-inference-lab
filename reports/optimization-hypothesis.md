# Optimization hypothesis (M1-21)

Written and committed before the code was changed.

## Evidence

From [profile-baseline.txt](profile-baseline.txt), 100 calls x 2000 iterations:

- `deterministic_mix` spends 0.125 s of 0.190 s in its **own** bytecode. `math.sin` and `math.cos`
  together take 0.043 s, and hashing about 0.002 s.
- `len()` is called 200,100 times, though the length never changes during a call.
- The loop also recomputes `values[i % n] * 0.001` from at most `n` distinct products, looks up
  `math.sin` and `math.cos` by name, and tests `i % 97` on every step to act on about 1% of them.

The profiler makes the run 3x slower and charges that mostly to function calls, so the real share of
`len`, `sin` and `cos` is smaller than shown. That strengthens the case for the loop's own overhead.

## Hypothesis

The bottleneck is repeated invariant work in the loop, not the maths. Moving it out of the loop will
lower p50 latency by **at least 15%** at 2000 iterations, with **bit-identical** results.

## Change

In `deterministic_mix` only: scale the values once, bind `sin` and `cos` to locals, and replace the
`i % 97` test with an outer loop over blocks of 97.

Not done, although faster: rewriting `sin(a+u) * cos(a-u)` with a trig identity. It rounds differently, so
it would be a different workload.

## How it could be wrong

- p50 improves by less than 15%, or by less than the spread between batches.
- p95 gets worse.
- Any golden value in `tests/test_workload.py` changes.
