"""Cross-platform process primitives (POSIX + Windows) — R95/R97/R96.

Every place that used POSIX-only APIs (``os.killpg``/``os.getpgid``/
``signal.SIGKILL``/``resource``/``start_new_session``) must go through this
module, so the same code runs on Windows and Linux.

Design notes
------------
* Existence checks never use ``os.kill(pid, 0)`` on Windows: CPython's Windows
  ``os.kill`` calls ``TerminateProcess`` for any signal other than the two
  console events, i.e. it would *kill* the process we only want to probe.
  Windows uses ``OpenProcess`` + ``GetExitCodeProcess`` instead.
* "Process group" does not exist on Windows.  ``process_group()`` returns None
  there and the watchdog falls back to killing the process tree
  (``taskkill /T /F``, then ``TerminateProcess``).
* Start tokens: Linux uses ``/proc/<pid>/stat`` field 22; Windows uses the
  process creation time from ``GetProcessTimes`` (100 ns units).  They guard
  against PID reuse the same way in both systems.
* The watchdog spawn uses ``start_new_session=True`` on POSIX and
  ``CREATE_NEW_PROCESS_GROUP`` (+``CREATE_NO_WINDOW``) on Windows.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys

IS_WINDOWS = sys.platform.startswith("win")

#: Windows constants are only defined on Windows in CPython's subprocess.
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
STILL_ACTIVE = 259
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
ERROR_ACCESS_DENIED = 5


# ---- existence ---------------------------------------------------------
def process_exists(pid: int | str | None) -> bool:
    """True if ``pid`` names a live process (never kills it)."""
    try:
        pid = int(pid)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if IS_WINDOWS:
        return _windows_process_exists(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _kernel32():
    """WinDLL with proper argtypes/restype (HANDLE is 64-bit on x64)."""
    import ctypes
    from ctypes import wintypes

    lib = ctypes.WinDLL("kernel32", use_last_error=True)
    lib.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    lib.OpenProcess.restype = wintypes.HANDLE
    lib.CloseHandle.argtypes = [wintypes.HANDLE]
    lib.CloseHandle.restype = wintypes.BOOL
    lib.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    lib.GetExitCodeProcess.restype = wintypes.BOOL
    lib.GetProcessTimes.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
    ]
    lib.GetProcessTimes.restype = wintypes.BOOL
    lib.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    lib.TerminateProcess.restype = wintypes.BOOL
    return lib


def _windows_process_exists(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    kernel32 = _kernel32()
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        # Access denied means the process exists but belongs to another user.
        return ctypes.get_last_error() == ERROR_ACCESS_DENIED
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return int(code.value) == STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


# ---- start tokens ------------------------------------------------------
def process_start_token(pid: int | None) -> int | None:
    """Stable identity of one process incarnation (Linux ticks / Windows creation time)."""
    try:
        pid = int(pid)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if pid <= 0:
        return None
    if IS_WINDOWS:
        return _windows_start_token(pid)
    return _linux_start_token(pid)


def _linux_start_token(pid: int) -> int | None:
    try:
        raw = open(f"/proc/{pid}/stat", encoding="utf-8").read()
        rest = raw.rsplit(")", 1)[1].split()
        return int(rest[19])
    except (OSError, ValueError, IndexError):
        return None


def _windows_start_token(pid: int) -> int | None:
    import ctypes
    from ctypes import wintypes

    kernel32 = _kernel32()
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not handle:
        return None
    try:
        created, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
        ok = kernel32.GetProcessTimes(
            handle, ctypes.byref(created), ctypes.byref(exited),
            ctypes.byref(kernel), ctypes.byref(user),
        )
        if not ok:
            return None
        return (int(created.dwHighDateTime) << 32) | int(created.dwLowDateTime)
    finally:
        kernel32.CloseHandle(handle)


# ---- groups ------------------------------------------------------------
def process_group(pid: int | None) -> int | None:
    """POSIX process-group id; ``None`` on Windows (no such concept)."""
    if IS_WINDOWS:
        return None
    try:
        return os.getpgid(int(pid))  # type: ignore[arg-type]
    except (OSError, TypeError, ValueError):
        return None


def own_process_group() -> int | None:
    if IS_WINDOWS:
        return None
    try:
        return os.getpgrp()
    except (OSError, AttributeError):  # pragma: no cover - defensive
        return None


# ---- termination -------------------------------------------------------
def terminate_process(pid: int, *, force: bool = True) -> bool:
    """Terminate one process (no tree)."""
    if IS_WINDOWS:
        return _windows_terminate(pid)
    try:
        os.kill(int(pid), signal.SIGKILL if force else signal.SIGTERM)
        return True
    except OSError:
        return False


def terminate_tree(pid: int, *, force: bool = True) -> bool:
    """Terminate ``pid`` and its descendants.

    POSIX: kill the process group (like the old ``os.killpg`` call).
    Windows: ``taskkill /T /F`` then ``TerminateProcess`` as a fallback.
    """
    if IS_WINDOWS:
        return _windows_terminate_tree(pid)
    try:
        pgid = os.getpgid(int(pid))
    except OSError:
        return terminate_process(pid, force=force)
    try:
        os.killpg(pgid, signal.SIGKILL if force else signal.SIGTERM)
        return True
    except OSError:
        return terminate_process(pid, force=force)


def _windows_terminate(pid: int) -> bool:
    PROCESS_TERMINATE = 0x0001
    kernel32 = _kernel32()
    handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, int(pid))
    if not handle:
        return False
    try:
        return bool(kernel32.TerminateProcess(handle, 1))
    finally:
        kernel32.CloseHandle(handle)


def _windows_terminate_tree(pid: int) -> bool:
    try:
        proc = subprocess.run(
            ["taskkill", "/PID", str(int(pid)), "/T", "/F"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW, timeout=10,
        )
        if proc.returncode == 0:
            return True
    except (OSError, subprocess.SubprocessError):
        pass
    return _windows_terminate(pid)


def kill_group_member(pid: int, pgid: int | None, *, force: bool = True) -> bool:
    """Kill a job process (and, on Windows, its tree) from the watchdog.

    POSIX: kill the group unless it is our own group (then kill the pid only,
    so the watchdog never kills itself); Windows: kill the process tree.
    """
    if IS_WINDOWS:
        return terminate_tree(int(pid), force=force)
    sig = (getattr(signal, "SIGKILL", None) or signal.SIGTERM) if force else signal.SIGTERM
    try:
        if pgid is not None and int(pgid) == own_process_group():
            os.kill(int(pid), sig)
        elif pgid is not None:
            os.killpg(int(pgid), sig)
        else:
            os.kill(int(pid), sig)
        return True
    except OSError:
        return False


# ---- spawning ----------------------------------------------------------
def spawn_kwargs(*, new_group: bool = True) -> dict:
    """Popen kwargs that put the child in its own group on both platforms."""
    if IS_WINDOWS:
        flags = CREATE_NO_WINDOW
        if new_group:
            flags |= CREATE_NEW_PROCESS_GROUP
        return {"creationflags": flags}
    return {"start_new_session": True} if new_group else {}
