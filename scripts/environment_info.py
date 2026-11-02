#!/usr/bin/env python3
"""Print Python and process environment details (Windows and Linux friendly)."""

from __future__ import annotations

import os
import platform
import sys


def main() -> None:
    print("=== Python environment ===")
    print(f"Python version: {sys.version}")
    print(f"Executable: {sys.executable}")
    print(f"Prefix: {sys.prefix}")
    print(f"Implementation: {platform.python_implementation()}")
    print(f"Default encoding: {sys.getdefaultencoding()}")

    print("\n=== Selected environment variables ===")
    keys = [
        "VIRTUAL_ENV",
        "PATH",
        "PYTHONPATH",
        "PROCESSOR_ARCHITECTURE",
        "NUMBER_OF_PROCESSORS",
        "OS",
        "COMPUTERNAME",
        "USERNAME",
    ]
    for key in keys:
        value = os.environ.get(key)
        if value is not None:
            if key == "PATH":
                print(f"{key}: <{len(value.split(os.pathsep))} entries>")
            else:
                print(f"{key}: {value}")

    print("\n=== Process ===")
    print(f"PID: {os.getpid()}")
    print(f"CWD: {os.getcwd()}")


if __name__ == "__main__":
    main()
