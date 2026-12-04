"""Below-normal CPU priority for offline jobs, so that the game (which may run on the same PC) keeps its frame rate;
above normal for a live controller (drive.py --env ros), the real-time process of the car computer.

    from lowprio import above_normal, below_normal, low_priority_pool
    below_normal()                          # this process
    above_normal()                          # a live controller (it holds the drive lease)
    with low_priority_pool(3) as ex: ...    # a ProcessPoolExecutor whose workers start at below-normal priority

Windows: SetPriorityClass(BELOW_NORMAL_PRIORITY_CLASS); elsewhere: os.nice(5) once. Failures are ignored.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

BELOW_NORMAL_PRIORITY_CLASS = 0x4000
ABOVE_NORMAL_PRIORITY_CLASS = 0x8000
_done = False


def below_normal() -> None:
    """Lower the priority of the calling process (idempotent, never raises)."""
    global _done
    if _done:
        return
    _done = True
    try:
        if sys.platform == "win32":
            k32 = _kernel32()
            k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
        elif hasattr(os, "nice"):
            os.nice(5)
    except Exception:  # noqa: BLE001
        pass


def above_normal() -> None:
    """Raise the calling process to above normal (Windows; elsewhere nothing). Never raises."""
    try:
        if sys.platform == "win32":
            k32 = _kernel32()
            k32.SetPriorityClass(k32.GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS)
    except Exception:  # noqa: BLE001
        pass


def low_priority_pool(max_workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=max(1, int(max_workers)), initializer=below_normal)


def priority_class() -> int | None:
    """The calling process's Windows priority class (None elsewhere); for tests."""
    if sys.platform != "win32":
        return None
    k32 = _kernel32()
    return int(k32.GetPriorityClass(k32.GetCurrentProcess()))


def _kernel32():
    """kernel32 with 64-bit-safe signatures (the default int restype truncates the process pseudo-handle)."""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetCurrentProcess.argtypes = []
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetPriorityClass.restype = wintypes.BOOL
    k32.GetPriorityClass.argtypes = [wintypes.HANDLE]
    k32.GetPriorityClass.restype = wintypes.DWORD
    return k32
