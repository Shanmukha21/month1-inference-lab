"""ctypes binding for engine/native/engine.cpp.

ctypes releases the GIL for the duration of each call, so a forward pass runs in
parallel with Python code such as the HTTP server.
"""

from __future__ import annotations

import ctypes as ct
import functools

import numpy as np

from engine.build import LIBRARY, SOURCE

# Order must match `enum Tensor` in engine.cpp.
TENSORS = [
    "embedding",
    "final_norm",
    "head",
    "attn_norm",
    "query",
    "key",
    "value",
    "output",
    "ffn_norm",
    "gate",
    "up",
    "down",
]


class Config(ct.Structure):
    _fields_ = [
        *(
            (name, ct.c_int32)
            for name in [
                "vocab",
                "dim",
                "layers",
                "heads",
                "kv_heads",
                "head_dim",
                "ffn",
                "max_positions",
                "blocks",
                "max_batch",
                "max_outputs",
                "threads",
                "quantized",
            ]
        ),
        ("norm_eps", ct.c_float),
        ("rope_theta", ct.c_float),
    ]


SAMPLE_DTYPE = np.dtype(
    [("temperature", "f4"), ("top_p", "f4"), ("top_k", "i4"), ("uniform", "f4")]
)


@functools.cache
def library() -> ct.CDLL:
    if not LIBRARY.exists():
        raise RuntimeError("Native core is not built. Run: python -m engine.build")
    if LIBRARY.stat().st_mtime < SOURCE.stat().st_mtime:
        raise RuntimeError("Native core is out of date. Run: python -m engine.build")
    lib = ct.CDLL(str(LIBRARY))
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    floats = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    params = np.ctypeslib.ndpointer(SAMPLE_DTYPE, flags="C_CONTIGUOUS")
    signatures = {
        "eng_cpu_supported": (ct.c_int32, []),
        "eng_block_tokens": (ct.c_int32, []),
        "eng_create": (ct.c_void_p, [ct.POINTER(Config)]),
        "eng_destroy": (None, [ct.c_void_p]),
        "eng_load": (ct.c_int32, [ct.c_void_p, ct.c_int32, ct.c_int32, floats]),
        "eng_ready": (ct.c_int32, [ct.c_void_p]),
        "eng_forward": (
            ct.c_int32,
            [ct.c_void_p, ct.c_int32, ints, ints, ints, ct.c_int32, ints, ct.c_int32]
            + [ct.c_int32, ints, params, ints, floats, ct.c_void_p],
        ),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    if not lib.eng_cpu_supported():
        raise RuntimeError("This engine needs a CPU with AVX2 and FMA")
    return lib


class NativeModel:
    """Owns one native engine: weights, KV memory and its thread team."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.block_tokens: int = library().eng_block_tokens()
        self._handle = library().eng_create(ct.byref(config))
        if not self._handle:
            raise RuntimeError(
                "Could not create the engine: bad config or out of memory"
            )

    def load(self, name: str, layer: int, data: np.ndarray) -> None:
        c = self.config
        attn, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
        expected = {
            "embedding": (c.vocab, c.dim),
            "head": (c.vocab, c.dim),
            "query": (attn, c.dim),
            "key": (kv, c.dim),
            "value": (kv, c.dim),
            "output": (c.dim, attn),
            "gate": (c.ffn, c.dim),
            "up": (c.ffn, c.dim),
            "down": (c.dim, c.ffn),
        }.get(name, (c.dim,))
        if data.shape != expected:
            raise ValueError(f"{name}: expected shape {expected}, got {data.shape}")
        data = np.ascontiguousarray(data, dtype=np.float32)
        if library().eng_load(self._handle, TENSORS.index(name), layer, data):
            raise RuntimeError(f"Could not load tensor {name} (layer {layer})")

    @property
    def ready(self) -> bool:
        return bool(library().eng_ready(self._handle))

    def forward(
        self,
        ids: np.ndarray,
        positions: np.ndarray,
        sequence: np.ndarray,
        tables: np.ndarray,
        output_rows: np.ndarray,
        params: np.ndarray,
        *,
        want_logits: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Run a batch and return (tokens, logprobs, logits) for each output row."""
        count = len(output_rows)
        if not len(ids) == len(positions) == len(sequence) or len(params) != count:
            raise ValueError("Batch arrays have inconsistent lengths")
        sampled = np.zeros(count, np.int32)
        logprobs = np.zeros(count, np.float32)
        logits = (
            np.zeros((count, self.config.vocab), np.float32) if want_logits else None
        )
        status = library().eng_forward(
            self._handle,
            len(ids),
            ids,
            positions,
            sequence,
            tables.shape[0],
            tables,
            tables.shape[1],
            count,
            output_rows,
            params,
            sampled,
            logprobs,
            None if logits is None else logits.ctypes.data,
        )
        if status:
            raise ValueError(
                "The native core rejected the batch: argument out of range"
            )
        return sampled, logprobs, logits

    def close(self) -> None:
        if self._handle:
            library().eng_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            self.close()
