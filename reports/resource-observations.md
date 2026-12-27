# Resource observations (M1-12)

Command: `python scripts/observe_resources.py`. It starts the API, warms it up, drives
`POST /predict` with 20,000 iterations per request, and samples the server process tree with
`psutil`. Machine details are in [environment.md](environment.md).

| server workers | client threads | requests | errors | req/s | p50 ms | p95 ms | server CPU cores used | server RSS MiB |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 1 | 200 | 0 | 126 | 7.7 | 8.8 | 0.79 | 55 |
| 1 | 4 | 300 | 0 | 135 | 29.3 | 31.8 | 0.89 | 55 |
| 4 | 4 | 1000 | 0 | 354 | 8.9 | 17.2 | 2.54 | 254 |

## Observations (measured)

- With one worker, going from 1 to 4 client threads raised throughput by 7% and p50 latency by 3.8x.
- One worker never used more than 0.89 of a core, on a machine with 8 cores.
- Four workers gave 2.6x the throughput of one worker at the same client concurrency, for 4.6x the memory.

## Hypotheses (not proven by this data)

- The GIL lets only one thread run the Python loop at a time, so extra client threads queue. The
  [concurrency experiment](concurrency-note.md) supports this without HTTP in the way.
- Four workers fall short of 4x partly because connections are not spread evenly across workers.
  That would also explain the wider p95. Per-worker request counts would test this.

## Limits of this method

CPU use is an average over the run, so short stalls are invisible. Memory is sampled every 100 ms,
so brief peaks can be missed. RSS counts shared pages once per process, which overstates the
four-worker total. The load generator ran on the same machine.

## The same check with system tools

| Need | Windows | Linux |
|---|---|---|
| Live CPU and memory | Task Manager, `Get-Process python` | `top`, `htop` |
| One process | `Get-Process -Id <pid> \| Format-List CPU,WorkingSet64` | `ps -o pid,pcpu,rss,cmd -p <pid>` |
| Free memory | `Get-CimInstance Win32_OperatingSystem` | `free -h` |
| Time a command | `Measure-Command { ... }` | `time ...` |

Task Manager's Processes tab shows CPU as a share of the whole machine: one busy core out of 16 logical
CPUs reads as about 6%. In `top` the same process reads 100%.
