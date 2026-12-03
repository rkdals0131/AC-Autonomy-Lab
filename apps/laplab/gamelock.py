"""One driving agent in the game at a time: a lock file with the owner's PID.

    with GameLock("drive.py g1"):          # raises GameLockHeld if a live process holds it
        ... drive the game ...
    # removed on exit (also on exceptions and, via atexit, on a normal interpreter exit)

File: bridge/recordings/.game.lock (git-ignored), JSON {pid, agent, started, host, cmd, proc_start}. A lock whose
PID is no longer running (or now belongs to another process: the process start time differs) is stale and is
taken over. drive.py and tune.py --env ros take it; anything else that arms DriveControl should too.
A hard kill leaves the file behind; the next start sees the dead PID and takes it over.
"""
from __future__ import annotations

import atexit
import datetime as dt
import json
import os
import socket
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCK_PATH = REPO / "bridge" / "recordings" / ".game.lock"


class GameLockHeld(RuntimeError):
    def __init__(self, info: dict, path: Path):
        self.info, self.path = info, path
        super().__init__(f"the game is in use: {path} held by PID {info.get('pid')} ({info.get('agent', '?')}, "
                         f"since {info.get('started', '?')})")


# ----------------------------------------------------------------------------------------------- processes
def _win_process(pid: int):
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    return k32, k32.OpenProcess(0x1000, False, int(pid))     # PROCESS_QUERY_LIMITED_INFORMATION


def process_start(pid: int) -> int | None:
    """Creation time of a process (Windows FILETIME; None if unknown / not running / not Windows)."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes
    k32, h = _win_process(pid)
    if not h:
        return None
    try:
        ft = [wintypes.FILETIME() for _ in range(4)]
        k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        if not k32.GetProcessTimes(h, *[ctypes.byref(f) for f in ft]):
            return None
        return (ft[0].dwHighDateTime << 32) | ft[0].dwLowDateTime
    finally:
        k32.CloseHandle(h)


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k32, h = _win_process(pid)
        if not h:
            # access denied still means the process exists
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return True
            return code.value == 259           # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_lock(path: Path | str | None = None) -> dict | None:
    p = Path(path if path is not None else LOCK_PATH)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (ValueError, OSError):
        return {"pid": -1, "corrupt": True}


def holder(path: Path | str | None = None) -> dict | None:
    """The live holder's info, or None (no lock, or a stale one)."""
    info = read_lock(path)
    if not info:
        return None
    pid = int(info.get("pid", -1))
    if not pid_alive(pid):
        return None
    ps = info.get("proc_start")
    if ps is not None and process_start(pid) not in (None, ps):
        return None                                  # PID reused by another process
    return info


# ----------------------------------------------------------------------------------------------- lock
class GameLock:
    def __init__(self, agent: str, path: Path | str | None = None):
        self.agent, self.path = agent, Path(path if path is not None else LOCK_PATH)
        self.held = False

    def acquire(self) -> "GameLock":
        if self.held:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        me = os.getpid()
        info = {"pid": me, "agent": self.agent, "host": socket.gethostname(),
                "started": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "cmd": " ".join(sys.argv)[:300], "proc_start": process_start(me)}
        for _ in range(3):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                h = holder(self.path)
                if h is not None and int(h.get("pid", -1)) != me:
                    raise GameLockHeld(h, self.path)
                try:                                 # stale (dead PID) or our own: take it over
                    self.path.unlink()
                except FileNotFoundError:
                    pass
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(info, f)
            self.held = True
            atexit.register(self.release)
            return self
        raise GameLockHeld(read_lock(self.path) or {}, self.path)

    def release(self) -> None:
        if not self.held:
            return
        self.held = False
        info = read_lock(self.path)
        if info and int(info.get("pid", -1)) == os.getpid():
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
        try:
            atexit.unregister(self.release)
        except Exception:  # noqa: BLE001
            pass

    def __enter__(self) -> "GameLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()
