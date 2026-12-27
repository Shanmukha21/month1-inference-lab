#!/usr/bin/env python3
"""Compare int8 with fp32 weights on real text: perplexity, KL divergence, agreement."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine._native import SAMPLE_DTYPE, NativeModel
from engine.tokenizer import ChatTokenizer
from engine.weights import load_model

WINDOW, CHUNK = 512, 64


def log_probabilities(model: NativeModel, ids: np.ndarray, start: int) -> np.ndarray:
    params = np.zeros(CHUNK, SAMPLE_DTYPE)
    params["top_p"] = 1
    rows = np.arange(CHUNK, dtype=np.int32)
    tables = np.arange(WINDOW // CHUNK, dtype=np.int32)[None]
    _, _, logits = model.forward(
        ids,
        rows + start,
        np.zeros(CHUNK, np.int32),
        tables,
        rows,
        params,
        want_logits=True,
    )
    logits = logits.astype(np.float64)
    logits -= logits.max(-1, keepdims=True)
    return logits - np.log(np.exp(logits).sum(-1, keepdims=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path, help="A UTF-8 text file with a few pages.")
    parser.add_argument(
        "--model", type=Path, default=ROOT / "models/SmolLM2-135M-Instruct"
    )
    parser.add_argument("--windows", type=int, default=7, help="Windows of 512 tokens.")
    args = parser.parse_args()

    text = args.text.read_text(encoding="utf-8-sig")
    ids = np.array(ChatTokenizer(args.model).encode(text), np.int32)
    windows = min(args.windows, (len(ids) - 1) // WINDOW)
    if windows < 1:
        raise SystemExit(
            f"The text has {len(ids)} tokens; at least {WINDOW + 1} are needed"
        )
    fp32, int8 = (
        load_model(
            args.model,
            quantized=quantized,
            blocks=WINDOW // CHUNK,
            max_batch=CHUNK,
            max_outputs=CHUNK,
            threads=4,
        )
        for quantized in (False, True)
    )
    loss32, loss8, divergence, agree = [], [], [], []
    for begin in range(0, windows * WINDOW, CHUNK):
        chunk = ids[begin : begin + CHUNK].copy()
        following = ids[begin + 1 : begin + CHUNK + 1]
        exact = log_probabilities(fp32, chunk, begin % WINDOW)
        rounded = log_probabilities(int8, chunk, begin % WINDOW)
        rows = np.arange(CHUNK)
        loss32.append(-exact[rows, following])
        loss8.append(-rounded[rows, following])
        divergence.append((np.exp(exact) * (exact - rounded)).sum(-1))
        agree.append(exact.argmax(-1) == rounded.argmax(-1))
    ppl32, ppl8 = np.exp(np.mean(loss32)), np.exp(np.mean(loss8))
    print(f"tokens:              {windows * WINDOW}")
    print(f"perplexity fp32:     {ppl32:.3f}")
    print(f"perplexity int8:     {ppl8:.3f} ({100 * (ppl8 / ppl32 - 1):+.2f}%)")
    print(f"mean KL divergence:  {np.mean(divergence):.5f}")
    print(f"same top token:      {100 * np.mean(agree):.1f}%")


if __name__ == "__main__":
    main()
