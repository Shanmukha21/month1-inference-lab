# Threads, processes and async (M1-18)

Command: `python scripts/concurrency_experiment.py` (16 tasks, 4 workers, median of 5 repeats).

| approach | CPU-bound s | speedup | I/O-bound s | speedup |
|---|--:|--:|--:|--:|
| sequential | 0.518 | 1.00x | 0.805 | 1.00x |
| threads | 0.503 | 1.03x | 0.202 | 3.99x |
| processes | 0.146 | 3.54x | 0.203 | 3.96x |
| async | 0.524 | 0.99x | 0.062 | 12.99x |

The CPU-bound task is 100,000 iterations of the lab workload. The I/O-bound task is a 50 ms sleep,
which stands in for waiting on a network or disk.

- **Threads** did nothing for the CPU-bound task. In CPython the GIL lets one thread run Python
  bytecode at a time. They worked for waiting, because a blocked thread releases the GIL.
- **Processes** sped up the CPU-bound task because each has its own interpreter and GIL. They cost
  start-up time, memory (about 50 MiB per API worker here) and copying of arguments and results.
- **Async** ran all 16 waits at once on one thread, so it was not held to 4 workers. It did nothing for
  CPU work, and a CPU-bound coroutine blocks every other request on the event loop.

| Work | Use |
|---|---|
| Many waits (sockets, databases) | async, or threads if the library is blocking |
| Python loops that burn CPU | processes |
| Native code that releases the GIL | threads, including threads inside the native library |

**An exception to "threads don't help".** The limit applies to Python bytecode, not to all code called
from Python. NumPy and any library called through `ctypes` release the GIL while native code runs. The
inference engine in this repository relies on that: its C++ threads use every core during a forward pass
while the Python event loop keeps serving requests.

Not covered: free-threaded CPython builds, where the GIL can be disabled.
