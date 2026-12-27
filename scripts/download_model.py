#!/usr/bin/env python3
"""Download SmolLM2-135M-Instruct (Apache-2.0, 269 MB) at a pinned revision."""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
SHA256 = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
}
TARGET = Path(__file__).resolve().parent.parent / "models" / REPO.split("/")[1]


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        path = TARGET / name
        if path.exists() and digest(path) == expected:
            print(f"{name}: already downloaded")
            continue
        print(f"{name}: downloading")
        partial = path.with_name(name + ".partial")
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        with (
            urllib.request.urlopen(url, timeout=60) as response,
            partial.open("wb") as out,
        ):
            shutil.copyfileobj(response, out, 1 << 20)
        if digest(partial) != expected:
            partial.unlink()
            print(f"{name}: checksum mismatch, download discarded", file=sys.stderr)
            return 1
        partial.replace(path)
    print(f"Model ready in {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
