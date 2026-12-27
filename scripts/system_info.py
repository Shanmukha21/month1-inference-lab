#!/usr/bin/env python3
"""Capture OS, CPU, and memory information where available."""

from __future__ import annotations

import platform
import subprocess


def _run(cmd: list[str]) -> str | None:
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def main() -> None:
    print("=== Operating system ===")
    print(f"System: {platform.system()} {platform.release()} ({platform.version()})")
    print(f"Machine: {platform.machine()}")
    print(f"Node: {platform.node()}")

    print("\n=== CPU ===")
    print(f"Processor: {platform.processor()}")
    print(f"Logical CPUs (Python): {os_cpu_count()}")

    if platform.system() == "Windows":
        wmic = _run(
            [
                "wmic",
                "cpu",
                "get",
                "Name,NumberOfCores,NumberOfLogicalProcessors",
                "/format:list",
            ]
        )
        if wmic:
            print(wmic)
    elif platform.system() == "Linux":
        lscpu = _run(["lscpu"])
        if lscpu:
            print(lscpu)

    print("\n=== Memory ===")
    if platform.system() == "Windows":
        mem = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ]
        )
        if mem:
            gib = int(mem) / (1024**3)
            print(f"TotalPhysicalMemory: {mem} bytes (~{gib:.2f} GiB)")
        else:
            legacy = _run(
                ["wmic", "computersystem", "get", "TotalPhysicalMemory", "/format:list"]
            )
            if legacy:
                print(legacy)
    elif platform.system() == "Linux":
        meminfo = _run(["grep", "MemTotal", "/proc/meminfo"])
        if meminfo:
            print(meminfo)

    print("\n=== GIL / concurrency note ===")
    print(
        "This lab runs CPU-bound Python in the default CPython interpreter. "
        "Threads help concurrent I/O but not parallel CPU execution of pure Python "
        "due to the GIL. For parallel CPU throughput, use multiple processes "
        "(uvicorn workers, multiprocessing) rather than threads alone."
    )


def os_cpu_count() -> int | str:
    try:
        import os

        return os.cpu_count() or "unknown"
    except Exception:
        return "unknown"


if __name__ == "__main__":
    main()
