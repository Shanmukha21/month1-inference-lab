#!/usr/bin/env python3
"""
Regenerate tests/fixtures/smollm2_reference.json with Hugging Face Transformers.

Needs torch and transformers, which the engine itself does not. Use a separate
environment: pip install torch transformers
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import transformers

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "Water boils at 100 degrees Celsius because",
    "naïve café 東京 🙂",
    "The quick brown fox jumps over the lazy dog. " * 12,
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float32
    )
    model.eval()
    cases = []
    for prompt in PROMPTS:
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            logits = model(ids).logits[0, -1]
            tokens = ids
            for _ in range(32):
                following = model(tokens).logits[0, -1].argmax().view(1, 1)
                tokens = torch.cat([tokens, following], dim=1)
        top = logits.topk(20)
        cases.append(
            {
                "prompt": prompt,
                "prompt_ids": ids[0].tolist(),
                "top_ids": top.indices.tolist(),
                "top_logits": [round(v, 5) for v in top.values.tolist()],
                "logit_mean": round(logits.mean().item(), 5),
                "greedy_ids": tokens[0, ids.shape[1] :].tolist(),
            }
        )
    chat = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi!"},
        {"role": "assistant", "content": "Hello."},
        {"role": "user", "content": "What is 2+2?"},
    ]
    chats = [
        {
            "messages": messages,
            "text": tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            ),
        }
        for messages in (chat, chat[1:2])
    ]
    for case in chats:
        case["ids"] = tokenizer(case["text"], add_special_tokens=False)["input_ids"]
    reference = {
        "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "generated_with": f"transformers {transformers.__version__}, "
        f"torch {torch.__version__}, float32",
        "cases": cases,
        "chats": chats,
    }
    args.out.write_text(
        json.dumps(reference, indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
