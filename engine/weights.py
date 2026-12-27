"""Load Hugging Face Llama checkpoints (config.json + model.safetensors)."""

from __future__ import annotations

import json
import mmap
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from engine._native import Config, NativeModel

LAYER_TENSORS = {
    "attn_norm": "input_layernorm",
    "query": "self_attn.q_proj",
    "key": "self_attn.k_proj",
    "value": "self_attn.v_proj",
    "output": "self_attn.o_proj",
    "ffn_norm": "post_attention_layernorm",
    "gate": "mlp.gate_proj",
    "up": "mlp.up_proj",
    "down": "mlp.down_proj",
}


class SafeTensors:
    """Read-only view of a .safetensors file; tensors are converted to fp32 on access."""

    def __init__(self, path: Path) -> None:
        with path.open("rb") as handle:
            self._map = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        size = int.from_bytes(self._map[:8], "little")
        if size > len(self._map) - 8:
            raise ValueError(f"{path} is truncated or not a safetensors file")
        self._header = json.loads(self._map[8 : 8 + size])
        self._header.pop("__metadata__", None)
        self._base = 8 + size
        end = max(entry["data_offsets"][1] for entry in self._header.values())
        if self._base + end > len(self._map):
            raise ValueError(f"{path} is truncated: expected {self._base + end} bytes")

    def __contains__(self, name: str) -> bool:
        return name in self._header

    def __getitem__(self, name: str) -> np.ndarray:
        entry = self._header[name]
        begin, end = entry["data_offsets"]
        storage = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}.get(entry["dtype"])
        if storage is None:
            raise ValueError(f"{name}: unsupported dtype {entry['dtype']}")
        count = (end - begin) // np.dtype(storage).itemsize
        raw = np.frombuffer(self._map, storage, count, self._base + begin)
        if entry["dtype"] == "BF16":  # bf16 is the upper half of an fp32
            raw = (raw.astype(np.uint32) << 16).view(np.float32)
        return raw.astype(np.float32, copy=False).reshape(entry["shape"])


def read_config(model_dir: Path) -> dict:
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    required = {
        "model_type": ("llama",),
        "hidden_act": ("silu",),
        "attention_bias": (False, None),
        "mlp_bias": (False, None),
        "rope_scaling": (None,),
    }
    for key, supported in required.items():
        if config.get(key) not in supported:
            raise ValueError(f"Unsupported model: {key}={config.get(key)!r}")
    return config


def named_tensors(
    config: dict, tensors: SafeTensors
) -> Iterator[tuple[str, int, np.ndarray]]:
    """Yield (native name, layer, data) for every tensor the engine needs."""
    embedding = tensors["model.embed_tokens.weight"]
    yield "embedding", 0, embedding
    yield "final_norm", 0, tensors["model.norm.weight"]
    tied = config.get("tie_word_embeddings", False) or "lm_head.weight" not in tensors
    yield "head", 0, embedding if tied else tensors["lm_head.weight"]
    for layer in range(config["num_hidden_layers"]):
        for name, source in LAYER_TENSORS.items():
            yield name, layer, tensors[f"model.layers.{layer}.{source}.weight"]


def load_model(
    model_dir: Path,
    *,
    quantized: bool,
    blocks: int,
    max_batch: int,
    max_outputs: int,
    threads: int,
    max_positions: int | None = None,
) -> NativeModel:
    hf = read_config(model_dir)
    heads = hf["num_attention_heads"]
    positions = hf["max_position_embeddings"]
    model = NativeModel(
        Config(
            vocab=hf["vocab_size"],
            dim=hf["hidden_size"],
            layers=hf["num_hidden_layers"],
            heads=heads,
            kv_heads=hf.get("num_key_value_heads") or heads,
            head_dim=hf.get("head_dim") or hf["hidden_size"] // heads,
            ffn=hf["intermediate_size"],
            max_positions=min(positions, max_positions or positions),
            blocks=blocks,
            max_batch=max_batch,
            max_outputs=max_outputs,
            threads=threads,
            quantized=int(quantized),
            norm_eps=hf["rms_norm_eps"],
            rope_theta=hf.get("rope_theta", 10_000.0),
        )
    )
    for name, layer, data in named_tensors(
        hf, SafeTensors(model_dir / "model.safetensors")
    ):
        model.load(name, layer, data)
    if not model.ready:
        raise RuntimeError("Checkpoint did not provide every tensor")
    return model
