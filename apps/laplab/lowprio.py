"""Below-normal CPU priority for offline jobs, so that the game (which may run on the same PC) keeps its frame rate;
above normal for a live controller (drive.py --env ros), the real-time process of the car computer.

    from lowprio import above_normal, below_normal, low_priority_pool
    below_normal()                          # this process
    above_normal()                          # a live controller (it holds the drive lease)
    ct = ControlThreads(); ct.tick()        # ... and its threads at real-time thread priority (once per frame)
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


THREAD_PRIORITY_TIME_CRITICAL = 15
THREAD_SET_INFORMATION = 0x0020


def control_thread(native_id: int | None = None) -> bool:
    """Real-time OS priority for one thread of a live controller (Windows THREAD_PRIORITY_TIME_CRITICAL: base 15 in
    any class but realtime, so neither normal work nor a lowered process class can hold it off the CPU). The calling
    thread when native_id is None. Only for threads that block between short bursts (a frame loop, a solver worker)
    or hold the GIL the loop waits for. Elsewhere nothing. Never raises; True when set."""
    if sys.platform != "win32":
        return False
    try:
        k32 = _kernel32()
        if native_id is None:
            return bool(k32.SetThreadPriority(k32.GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL))
        h = k32.OpenThread(THREAD_SET_INFORMATION, False, int(native_id))
        if not h:
            return False
        try:
            return bool(k32.SetThreadPriority(h, THREAD_PRIORITY_TIME_CRITICAL))
        finally:
            k32.CloseHandle(h)
    except Exception:  # noqa: BLE001
        return False


def thread_priority(native_id: int) -> int | None:
    """A thread's Windows priority level (THREAD_PRIORITY_*; None elsewhere or when it cannot be read); for tests."""
    if sys.platform != "win32":
        return None
    k32 = _kernel32()
    h = k32.OpenThread(0x0040, False, int(native_id))       # THREAD_QUERY_INFORMATION
    if not h:
        return None
    try:
        return int(k32.GetThreadPriority(h))
    finally:
        k32.CloseHandle(h)


class ControlThreads:
    """Keeps every Python thread of a live controller at control_thread priority: the frame loop's own and the
    ones whose GIL it waits for (the MPC's solver worker and spare loader, the map-refit worker). A thread holding
    the GIL at a lower priority than the loop would starve the loop under load (priority inversion through the GIL).
    tick() (once per frame) raises the threads started since the last tick.

    It also keeps the process's priority class (the one at the first keep_class(): above normal for a live
    controller): a process tamer (Process Lasso's ProBalance) lowers a busy normal-class process for a few seconds and
    then "restores" the class it saw first, normal, over a later above_normal() (measured: K2, docs/16 section 2.2).
    The frame loop's own threads stay at time-critical either way, but the DDS threads that carry its frames and
    commands drop to the class's base, below the batch work (and the frames stop arriving on a saturated machine).
    keep_class() keeps it (a time-critical thread, also while no frame ticks: start-up, the relay wait, the arm);
    tick() checks it too; class_restores counts the restores."""

    def __init__(self):
        self.done: set[int] = set()
        self.raised: dict[str, int] = {}    # thread name -> how many of that name were raised (for the result)
        self.keeper = keep_class()

    @property
    def class_restores(self) -> int:
        return self.keeper.restores if self.keeper is not None else 0

    def tick(self) -> None:
        import threading
        if self.keeper is not None:
            self.keeper.check()
        for t in threading.enumerate():
            nid = t.native_id
            if nid is not None and nid not in self.done:
                self.done.add(nid)
                if control_thread(nid):
                    name = t.name.split(" ")[0]
                    self.raised[name] = self.raised.get(name, 0) + 1


class _ClassKeeper:
    """Puts the process's priority class back to `cls` (check(); a time-critical thread checks every period_s)."""

    def __init__(self, cls: int, period_s: float):
        import threading
        self.cls, self.restores = cls, 0
        self._mu = threading.Lock()
        threading.Thread(target=self._run, args=(period_s,), name="class-keeper", daemon=True).start()

    def _run(self, period_s: float) -> None:
        import time
        control_thread()
        while True:
            time.sleep(period_s)
            self.check()

    def check(self) -> None:
        c = priority_class()
        if c is not None and c != self.cls:
            k32 = _k32()
            if k32.SetPriorityClass(k32.GetCurrentProcess(), self.cls):
                with self._mu:
                    self.restores += 1


_keeper: _ClassKeeper | None = None


def keep_class(period_s: float = 0.05) -> _ClassKeeper | None:
    """Keep the calling process in its current priority class for the rest of its life (Windows; None elsewhere):
    a live controller calls it right after above_normal(), before its heavy imports. A process tamer (Process
    Lasso's ProBalance) lowers a busy process of the normal class for a few seconds and then "restores" the class it
    saw first, normal, over a later above_normal() (K2, docs/16 section 2.2); in a lowered class the DDS threads that
    carry the frames and commands (and a start-up still importing) fall below the batch work. Idempotent."""
    global _keeper
    if _keeper is None:
        c = priority_class()
        if c is not None:
            _keeper = _ClassKeeper(c, period_s)
    return _keeper


class LoopGC:
    """No full garbage collection while a live controller drives. A full (generation 2) collection stops every
    thread for as long as it scans the heap, and the heap grows over a run (the per-frame logs): 67 ms on the DynEnv
    mock at the end of a skidpad run, triggered by any thread's allocations (the map-refit worker's). Inside the
    block the automatic collector is off; tick() (right after a command is sent, while the next frame is in flight)
    collects the young generations when enough objects were allocated (1-2 ms); the old generation's cyclic
    garbage waits for the end of the block, where the collector is back on and a full collection runs."""

    YOUNG = 700         # gc.get_count()[0] (allocations minus frees since the last young collection) before tick collects

    def __init__(self):
        self.young = 0
        self.was = True

    def __enter__(self):
        import gc
        self.was = gc.isenabled()
        gc.collect()
        gc.disable()
        return self

    def tick(self) -> None:
        import gc
        if gc.get_count()[0] > self.YOUNG:
            gc.collect(1)
            self.young += 1

    def __exit__(self, *exc):
        import gc
        if self.was:
            gc.enable()
        gc.collect()
        return False


class _PMC(__import__("ctypes").Structure):
    from ctypes import c_size_t as _S, c_ulong as _U
    _fields_ = [("cb", _U), ("PageFaultCount", _U), ("PeakWorkingSetSize", _S), ("WorkingSetSize", _S),
                ("QuotaPeakPagedPoolUsage", _S), ("QuotaPagedPoolUsage", _S), ("QuotaPeakNonPagedPoolUsage", _S),
                ("QuotaNonPagedPoolUsage", _S), ("PagefileUsage", _S), ("PeakPagefileUsage", _S)]


_psapi = None


def process_counters() -> tuple[int, int, int] | None:
    """(page faults so far, working set bytes, priority class) of the calling process (Windows; None elsewhere or on
    failure). A few microseconds: cheap enough for once per frame. A stall's page faults (a trimmed working set) and
    a priority class changed behind the process's back (a process tamer) show up in these."""
    global _psapi
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        k32 = _k32()
        if _psapi is None:
            _psapi = ctypes.WinDLL("psapi")
            _psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            _psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        c = _PMC()
        c.cb = ctypes.sizeof(_PMC)
        h = k32.GetCurrentProcess()
        if not _psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            return None
        return int(c.PageFaultCount), int(c.WorkingSetSize), int(k32.GetPriorityClass(h))
    except Exception:  # noqa: BLE001
        return None


_k32_cached = None


def _k32():
    global _k32_cached
    if _k32_cached is None:
        _k32_cached = _kernel32()
    return _k32_cached


def low_priority_pool(max_workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=max(1, int(max_workers)), initializer=below_normal)


def priority_class() -> int | None:
    """The calling process's Windows priority class (None elsewhere)."""
    if sys.platform != "win32":
        return None
    k32 = _k32()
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
    k32.GetCurrentThread.restype = wintypes.HANDLE
    k32.GetCurrentThread.argtypes = []
    k32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenThread.restype = wintypes.HANDLE
    k32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
    k32.SetThreadPriority.restype = wintypes.BOOL
    k32.GetThreadPriority.argtypes = [wintypes.HANDLE]
    k32.GetThreadPriority.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    return k32
