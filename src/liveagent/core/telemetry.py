"""Lightweight RAM, VRAM, and latency measurement helpers."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as w
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RuntimeMetrics:
    """Measured latencies and memory footprint for one agent step."""

    reflex_ms: float = 0.0
    capture_ms: float = 0.0
    inference_ms: float = 0.0
    execution_ms: float = 0.0
    total_ms: float = 0.0
    ram_mb: float = 0.0
    vram_used_mb: int | None = None
    vram_total_mb: int | None = None


if sys.platform == "win32":
    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", w.DWORD),
            ("PageFaultCount", w.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]


def get_process_memory_mb() -> float:
    """Return current Python process working-set RAM usage in MiB."""
    if sys.platform != "win32":
        return 0.0
    try:
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = w.HANDLE
        handle = kernel32.GetCurrentProcess()

        get_mem = getattr(kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        get_mem.argtypes = [w.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), w.DWORD]
        get_mem.restype = w.BOOL

        ok = get_mem(handle, ctypes.byref(counters), counters.cb)
        if ok:
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        return 0.0
    return 0.0


def get_gpu_memory_mb() -> tuple[int, int] | None:
    """Query (used_mib, total_mib) via nvidia-smi if available, else None."""
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if completed.returncode != 0:
            return None
        first_line = completed.stdout.strip().splitlines()[0]
        used_str, total_str = (part.strip() for part in first_line.split(",", maxsplit=1))
        return int(used_str), int(total_str)
    except Exception:
        return None
