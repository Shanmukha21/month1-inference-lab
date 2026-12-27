"""A tiny random Llama checkpoint, and an independent NumPy version to check against.

The sizes are deliberately awkward: nothing is a multiple of the kernels' panel or group
sizes, and heads * head_dim differs from the hidden size.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CONFIG = {
    "model_type": "llama",
    "hidden_act": "silu",
    "vocab_size": 300,
    "hidden_size": 72,
    "intermediate_size": 100,
    "num_hidden_layers": 2,
    "num_attention_heads": 6,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10_000.0,
    "tie_word_embeddings": False,
    "eos_token_id": 299,
}
IM_START, IM_END, EOS = 297, 298, 299


def random_tensors(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    c = CONFIG
    dim, ffn, vocab = c["hidden_size"], c["intermediate_size"], c["vocab_size"]
    attn = c["num_attention_heads"] * c["head_dim"]
    kv = c["num_key_value_heads"] * c["head_dim"]

    def matrix(rows: int, columns: int, scale: float = 1.0) -> np.ndarray:
        return rng.normal(0, scale / np.sqrt(columns), (rows, columns)).astype(
            np.float32
        )

    tensors = {
        "model.embed_tokens.weight": matrix(vocab, dim, 8.0),
        "model.norm.weight": rng.uniform(0.5, 1.5, dim).astype(np.float32),
        "lm_head.weight": matrix(vocab, dim, 2.0),
    }
    for layer in range(c["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        tensors |= {
            prefix + "input_layernorm.weight": rng.uniform(0.5, 1.5, dim).astype("f4"),
            prefix + "self_attn.q_proj.weight": matrix(attn, dim, 2.0),
            prefix + "self_attn.k_proj.weight": matrix(kv, dim, 2.0),
            prefix + "self_attn.v_proj.weight": matrix(kv, dim),
            prefix + "self_attn.o_proj.weight": matrix(dim, attn),
            prefix + "post_attention_layernorm.weight": rng.uniform(
                0.5, 1.5, dim
            ).astype("f4"),
            prefix + "mlp.gate_proj.weight": matrix(ffn, dim, 2.0),
            prefix + "mlp.up_proj.weight": matrix(ffn, dim),
            prefix + "mlp.down_proj.weight": matrix(dim, ffn),
        }
    return tensors


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header, offset = {}, 0
    for name, data in tensors.items():
        header[name] = {
            "dtype": "F32",
            "shape": list(data.shape),
            "data_offsets": [offset, offset + data.nbytes],
        }
        offset += data.nbytes
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as out:
        out.write(len(encoded).to_bytes(8, "little") + encoded)
        for data in tensors.values():
            out.write(data.tobytes())


def write_tokenizer(path: Path) -> None:
    """One token per byte, plus the special tokens the chat format needs."""
    # The GPT-2 byte-to-character table used by the ByteLevel components.
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    extra = iter(range(256, 512))
    characters = [chr(b) if b in printable else chr(next(extra)) for b in range(256)]
    added = [(IM_START, "<|im_start|>"), (IM_END, "<|im_end|>"), (EOS, "<|eos|>")]
    byte_level = {
        "type": "ByteLevel",
        "add_prefix_space": False,
        "trim_offsets": True,
        "use_regex": True,
    }
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": i,
                "content": content,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for i, content in added
        ],
        "normalizer": None,
        "pre_tokenizer": byte_level,
        "post_processor": None,
        "decoder": byte_level,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "vocab": {c: i for i, c in enumerate(characters)}
            | {c: i for i, c in added},
            "merges": [],
        },
    }
    path.write_text(json.dumps(tokenizer), encoding="utf-8")


def write_model(directory: Path) -> dict[str, np.ndarray]:
    tensors = random_tensors()
    (directory / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    write_safetensors(directory / "model.safetensors", tensors)
    write_tokenizer(directory / "tokenizer.json")
    return tensors


def round_to_int8(x: np.ndarray) -> np.ndarray:
    """Round to 8 bits with one scale per 32 columns, as the int8 kernels do."""
    columns = x.shape[-1]
    padded = np.pad(x, [(0, 0), (0, -columns % 32)]).astype(np.float32)
    groups = padded.reshape(len(x), -1, 32)
    peak = np.abs(groups).max(-1, keepdims=True)
    peak[peak == 0] = 1
    rounded = np.round(groups * (127 / peak)).astype(np.float64) * (peak / 127)
    return rounded.reshape(len(x), -1)[:, :columns]


def reference_logits(
    tensors: dict[str, np.ndarray], ids: list[int], *, int8: bool = False
) -> np.ndarray:
    """Logits at every position, written straight from the architecture in float64.

    With ``int8`` both operands of every matrix product are rounded to 8 bits first.
    """
    c = CONFIG
    heads, kv_heads, size = (
        c["num_attention_heads"],
        c["num_key_value_heads"],
        c["head_dim"],
    )
    w = {name: data.astype(np.float64) for name, data in tensors.items()}
    n = len(ids)

    def product(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
        if int8:
            x, weight = round_to_int8(x), round_to_int8(weight)
        return x @ weight.T

    def norm(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
        return x / np.sqrt((x**2).mean(-1, keepdims=True) + c["rms_norm_eps"]) * weight

    frequencies = c["rope_theta"] ** (-np.arange(0, size, 2) / size)
    angles = np.arange(n)[:, None] * frequencies
    cos, sin = np.cos(angles), np.sin(angles)

    def rotate(x: np.ndarray) -> np.ndarray:  # x: [heads, positions, size]
        a, b = x[..., : size // 2], x[..., size // 2 :]
        return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)

    def split(x: np.ndarray, count: int) -> np.ndarray:
        return x.reshape(n, count, size).transpose(1, 0, 2)

    x = w["model.embed_tokens.weight"][ids]
    future = np.triu(np.full((n, n), -np.inf), 1)
    for layer in range(c["num_hidden_layers"]):
        p = f"model.layers.{layer}."
        h = norm(x, w[p + "input_layernorm.weight"])
        q = rotate(split(product(h, w[p + "self_attn.q_proj.weight"]), heads))
        k = rotate(split(product(h, w[p + "self_attn.k_proj.weight"]), kv_heads))
        v = split(product(h, w[p + "self_attn.v_proj.weight"]), kv_heads)
        k, v = (np.repeat(t, heads // kv_heads, axis=0) for t in (k, v))
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(size) + future
        weights = np.exp(scores - scores.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        mixed = (weights @ v).transpose(1, 0, 2).reshape(n, -1)
        x = x + product(mixed, w[p + "self_attn.o_proj.weight"])
        h = norm(x, w[p + "post_attention_layernorm.weight"])
        gate = product(h, w[p + "mlp.gate_proj.weight"])
        gated = gate / (1 + np.exp(-gate)) * product(h, w[p + "mlp.up_proj.weight"])
        x = x + product(gated, w[p + "mlp.down_proj.weight"])
    return product(norm(x, w["model.norm.weight"]), w["lm_head.weight"])
