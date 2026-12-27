"""Compile the native core: ``python -m engine.build``.

Uses the compiler named by the CXX environment variable if set, otherwise the clang
bundled in the ``ziglang`` pip package, otherwise g++ or clang++ from PATH.
"""

from __future__ import annotations

import importlib.util
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).parent / "native" / "engine.cpp"
LIBRARY = SOURCE.with_name("engine.dll" if os.name == "nt" else "engine.so")


def compiler() -> list[str]:
    if os.environ.get("CXX"):
        return [*shlex.split(os.environ["CXX"]), "-march=x86-64-v3"]
    if importlib.util.find_spec("ziglang"):
        return [sys.executable, "-m", "ziglang", "c++", "-mcpu=x86_64_v3"]
    for name in ("g++", "clang++"):
        if shutil.which(name):
            return [name, "-march=x86-64-v3"]
    raise SystemExit("No C++ compiler found. Run: pip install ziglang")


def build() -> Path:
    command = [*compiler(), "-std=c++17", "-O3", "-Wall", "-Wextra", "-shared"]
    if os.name != "nt":
        command += ["-fPIC", "-fvisibility=hidden", "-pthread"]
    # Build next to the target and rename, so a failed build never leaves a broken file.
    partial = LIBRARY.with_name("partial-" + LIBRARY.name)
    subprocess.run([*command, "-o", str(partial), str(SOURCE)], check=True)
    partial.replace(LIBRARY)
    return LIBRARY


if __name__ == "__main__":
    print(f"Built {build()}")
