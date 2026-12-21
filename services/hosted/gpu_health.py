"""GPU room left for the assistance workers (SAM, detectors, class predictor).

Another program holding most of a GPU's memory makes those workers fail to
load, and an editor waiting on one stops autosaving, so the health check
reports it. Memory is read with nvidia-smi; a host without it reports nothing.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from collections.abc import Iterable

MIB = 1024 * 1024
_CACHE_SECONDS = 15.0
_lock = threading.Lock()
_cache: tuple[float, tuple | None] = (0.0, None)


def minimum_free_mib() -> int:
    """Room the assistance models need on one GPU (TATOR_HOSTED_GPU_MIN_FREE_MB)."""
    try:
        return max(0, int(os.environ.get("TATOR_HOSTED_GPU_MIN_FREE_MB", "6144")))
    except ValueError:
        return 6144


def _rows(arguments):
    output = subprocess.run(["nvidia-smi", *arguments, "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=3, check=True).stdout
    return [[cell.strip() for cell in line.split(",")] for line in output.splitlines() if line.strip()]


def _measure():
    global _cache
    with _lock:
        at, value = _cache
        if time.monotonic() - at < _CACHE_SECONDS:
            return value
        value = None
        if shutil.which("nvidia-smi"):
            try:
                gpus = _rows(["--query-gpu=index,uuid,memory.total,memory.used"])
                apps = _rows(["--query-compute-apps=pid,gpu_uuid,used_memory"])
                value = (tuple((index, uuid, int(total), int(used)) for index, uuid, total, used in gpus),
                         tuple((int(pid), uuid, int(used)) for pid, uuid, used in apps if used.isdigit()))
            except (OSError, subprocess.SubprocessError, ValueError):
                value = None
        _cache = (time.monotonic(), value)
        return value


def _visible(index, uuid):
    tokens = os.environ.get("CUDA_VISIBLE_DEVICES")
    if tokens is None:
        return True
    tokens = [token.strip() for token in tokens.split(",") if token.strip()]
    return any(token == index or token == uuid or (token.startswith("GPU-") and uuid.startswith(token)) for token in tokens)


def headroom(own_pids: Iterable[int] = ()) -> dict | None:
    """The best visible GPU's memory, counting Tator's own workers as free.

    Returns None when it cannot be measured (no NVIDIA tools or no GPU).
    """
    measured = _measure()
    if not measured:
        return None
    gpus, apps = measured
    own = set(own_pids)
    best = None
    for index, uuid, total, used in gpus:
        if not _visible(index, uuid):
            continue
        ours = sum(memory for pid, app_uuid, memory in apps if app_uuid == uuid and pid in own)
        others = max(0, used - ours)
        room = {"total_mib": total, "used_by_others_mib": others, "available_mib": max(0, total - others)}
        if best is None or room["available_mib"] > best["available_mib"]:
            best = room
    if best is None:
        return None
    best["minimum_mib"] = minimum_free_mib()
    best["state"] = "ok" if best["available_mib"] >= best["minimum_mib"] else "starved"
    return best


def available_memory_bytes() -> int | None:
    """MemAvailable from /proc/meminfo, or None off Linux."""
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None
