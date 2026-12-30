# Inference engine: design, correctness and performance

A CPU engine for Llama-architecture models, tested with SmolLM2-135M-Instruct. On this machine it generated
1.3x to 2.3x as many tokens per second as llama.cpp under the same HTTP load.

## Design

| Part | What it does |
|---|---|
| [`engine/native/engine.cpp`](../engine/native/engine.cpp) | Forward pass and sampling in C++: AVX2 int8 and fp32 kernels, thread team, KV cache memory |
| [`engine/blocks.py`](../engine/blocks.py) | Splits the KV cache into 64-token blocks and shares blocks between prompts with the same beginning |
| [`engine/core.py`](../engine/core.py) | Continuous batching: requests join and leave between tokens, long prompts are processed in chunks, and the newest request is paused if memory runs out |
| [`engine/service.py`](../engine/service.py) | Runs the engine on its own thread and streams tokens to asyncio |
| [`app/llm.py`](../app/llm.py) | OpenAI-compatible HTTP API |

**Output does not depend on load.** Every value is accumulated in a fixed order, whatever else is in the batch. The
same request therefore gives bit-identical output alone or batched, with any thread count, after being paused, and
with or without a prefix-cache hit. The tests check this with exact equality.

## Correctness

| Check | Result |
|---|---|
| fp32 against Hugging Face Transformers, 5 prompts | top-20 logits within 0.00004; all 160 greedy tokens equal |
| int8 against a NumPy model with the same rounding | difference below 0.000001 |
| int8 against fp32, 3584 tokens of *Alice in Wonderland* | perplexity +0.53%, mean KL 0.0041, same top token 95.7% |
| llama.cpp Q8_0 against its F16 model, similar text | perplexity +0.48%, mean KL 0.0038 |

int8 output is close to fp32 but not the same: greedy text can differ after some tokens.

One-off sanitizer builds were also run on Linux. ThreadSanitizer found a race in the thread team's barrier, which was
fixed; 25,000 forward passes were clean afterwards. 15,000 passes with a guard page after every buffer found no
overruns. Those harnesses are not part of the repository.

## Performance against llama.cpp

Both servers streamed the same prompts to the same load generator: 128 prompt tokens, 64 output tokens, int8 weights,
3 alternating rounds, no errors in 900 requests. llama.cpp is build b13732 (official Windows CPU release). It was run
with 4 and with 8 generation threads, and the better result is shown.

| Clients | Output tok/s, this engine | llama.cpp | Ratio | First token p50 / p95 ms, this engine | llama.cpp |
|--:|--:|--:|--:|--:|--:|
| 1 | 182 | 142 | 1.3x | 44 / 49 | 108 / 119 |
| 4 | 461 | 250 | 1.8x | 91 / 170 | 418 / 451 |
| 16 | 704 | 300 | 2.3x | 132 / 632 | 1679 / 1763 |
| 4, with 576 of 640 prompt tokens shared | 423 | 222 | 1.9x | 78 / 165 | 273 / 304 |

Every row, with its range: `python scripts/benchmark_llm.py --csv benchmarks/llm_http.csv --report`.

**What limits it.** A single request is limited by memory bandwidth, because each token reads all the weights. Batches
reuse each weight for several tokens and are limited by the int8 kernel, which takes most of the time. Small batches
therefore run on half the threads: with one sequence, 4 threads gave 222 tok/s and 8 gave 184.

## Long prompts

Every token attends to the whole history, which at 7,500 tokens is about 11.5 MB per layer and does not fit in a
core's own cache. Attention first read all of it separately for each token and head. It now reads each 16 KB block once
for a group of up to 8 tokens and the 3 query heads that share it. The generated tokens are identical.

| History | First token, nothing cached | First token, history cached + 100 new | Generation |
|--:|--:|--:|--:|
| 500 | 289 to 268 ms | 126 to 97 ms | 121 to 130 tok/s |
| 2000 | 2.5 to 1.6 s | 308 to 129 ms | 80 to 92 tok/s |
| 7500 | 30.1 to 12.9 s | 834 to 345 ms | 38 to 45 tok/s |

Medians of 3 alternating rounds on mains power, with other programs open: `python scripts/benchmark_long_prompts.py --report`.
Long prompts are still limited by attention, whose cost grows with the square of the prompt length. The llama.cpp
comparison above was measured before this change and has not been repeated for long prompts.

## Limits

- One small model on one laptop. llama.cpp supports far more models and hardware, and the gap may differ for larger models.
- Needs an x86 CPU with AVX2 and FMA. There is no GPU or ARM support, and no 4-bit weights.
- Llama architecture only. Rope scaling, attention bias and sharded checkpoints are refused with an error.
- One process per model. If the engine hits an internal error it stops, `/ready` returns 503, and the server must be restarted.
- No authentication or per-user limits. Do not expose it to the internet as it is.

## Reproduce

```powershell
python scripts/evaluate_quantization.py path\to\text.txt
uvicorn app.main:app --port 8000 --no-access-log
python scripts/benchmark_llm.py --port 8000 --csv my_run.csv
```

For llama.cpp, use `SmolLM2-135M-Instruct-Q8_0.gguf` from `bartowski/SmolLM2-135M-Instruct-GGUF`:

```powershell
llama-server -m SmolLM2-135M-Instruct-Q8_0.gguf --port 8124 -c 8192 -np 16 -kvu -t 4 -tb 8
python scripts/benchmark_llm.py --name llama.cpp --port 8124 --csv my_run.csv
```
