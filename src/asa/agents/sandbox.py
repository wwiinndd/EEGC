"""Subprocess sandbox for custom/agent-authored tools (R72/R97.2/R97.3).

Custom tools always run in a child process (toolenv interpreter when available)
with a hard timeout; on timeout the whole process group is killed.  This module
is deliberately small and dependency-free so tests can exercise it directly.

R72 adds ``guard=True``: before user code runs, a small prelude installs

* a ``sys.addaudithook`` that denies network, subprocess/fork/exec and file
  writes (unless a scratch directory is explicitly provided) and restricts
  reads to the working directory, the interpreter prefixes and system library
  paths (the data directory is therefore read-only);
* POSIX resource limits (CPU, address space, file size, open files) derived
  from ``timeout``.  Windows has no ``resource`` module; the audit guards still
  apply, resource limits are reported as unavailable.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from ..core.errors import AsaError
from ..core.process import spawn_kwargs, terminate_tree

#: Default address-space cap for guarded tools (2 GiB).
DEFAULT_MEMORY_MB = 2048


def _python(data_root: str | Path | None) -> str:
    if data_root:
        try:
            from ..core import toolenv
            p = toolenv.paths(data_root)
            if Path(p["python"]).exists():
                return p["python"]
        except Exception:  # noqa: BLE001
            pass
    return sys.executable


def _guard_prelude(*, timeout: float, memory_mb: int) -> str:
    """Code prepended to guarded tool code (POSIX limits best-effort)."""
    return f'''\
import os as _asa_os, sys as _asa_sys
try:
    import resource as _asa_resource  # windows-compat: allow (guarded by try/except)
except Exception:  # Windows
    _asa_resource = None
_ASA_TIMEOUT = {float(timeout)!r}
_ASA_MEMORY_MB = {int(memory_mb)!r}
_asa_read_roots = [p for p in _asa_os.environ.get("ASA_TOOL_READ_ROOTS", "").split(_asa_os.pathsep) if p]
_asa_read_roots += [_asa_os.getcwd(), _asa_sys.prefix, _asa_sys.base_prefix,
                    "/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc/ld.so.cache",
                    "/dev/urandom", "/dev/null", "/proc/self", "/sys/devices"]

def _asa_norm(path):
    try:
        return _asa_os.path.realpath(_asa_os.fspath(path))
    except Exception:
        return ""

def _asa_under(path, roots):
    for root in roots:
        try:
            root = _asa_os.path.realpath(root)
        except Exception:
            continue
        if not root:
            continue
        if path == root or path.startswith(root.rstrip(_asa_os.sep) + _asa_os.sep):
            return True
    return False

def _asa_audit(event, args):
    if event == "open":
        values = list(args) + [None, None, None]
        path, mode, flags = values[0], values[1], values[2]
        if isinstance(path, int):
            return
        full = _asa_norm(path)
        if not full:
            return
        writing = isinstance(mode, str) and any(ch in mode for ch in "wax+")
        if not writing and isinstance(flags, int):
            writing = bool(flags & (_asa_os.O_WRONLY | _asa_os.O_RDWR | _asa_os.O_CREAT
                                    | _asa_os.O_TRUNC | _asa_os.O_APPEND))
        if writing:
            scratch = _asa_os.environ.get("ASA_TOOL_SCRATCH")
            if scratch and _asa_under(full, [scratch]):
                return
            raise PermissionError("sandbox: write outside ASA_TOOL_SCRATCH denied: " + full)
        if not _asa_under(full, _asa_read_roots):
            raise PermissionError("sandbox: read outside allowed roots denied: " + full)
        return
    if (event.startswith("socket.") or event.startswith("urllib.")
            or event.startswith("http.client.") or event in ("ftplib.connect",)):
        raise PermissionError("sandbox: network disabled (" + event + ")")
    if event in ("subprocess.Popen", "os.system", "os.exec", "os.spawn",
                 "os.fork", "os.forkpty", "os.posix_spawn", "os.startfile"):
        raise PermissionError("sandbox: subprocess disabled (" + event + ")")

_asa_sys.addaudithook(_asa_audit)
_asa_sys.path.insert(0, _asa_os.getcwd())
if _asa_resource is not None:
    _asa_limits = [
        ("RLIMIT_CPU", max(1, int(_ASA_TIMEOUT) + 1)),
        ("RLIMIT_AS", _ASA_MEMORY_MB * 1024 * 1024),
        ("RLIMIT_FSIZE", 16 * 1024 * 1024),
        ("RLIMIT_NOFILE", 128),
    ]
    for _asa_name, _asa_value in _asa_limits:
        try:
            _asa_resource.setrlimit(getattr(_asa_resource, _asa_name),
                                    (_asa_value, _asa_value))
        except Exception:
            pass
'''


def run_python(code: str, *, data_root: str | Path | None = None, timeout: float = 30.0,
               env: dict | None = None, cwd: str | Path | None = None,
               guard: bool = False, memory_mb: int = DEFAULT_MEMORY_MB,
               scratch: str | Path | None = None) -> dict:
    """Run isolated Python ``code``; kill the process group on timeout.

    ``guard=True`` enables the R72 sandbox (audit hook + resource limits).
    ``scratch`` is the only directory where a guarded tool may write.
    """
    timeout = max(0.1, float(timeout))
    child_env = dict(os.environ)
    child_env.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"})
    child_env.update(env or {})
    workdir = str(cwd or (Path(data_root) if data_root else os.getcwd()))
    if guard:
        if scratch:
            scratch_path = Path(scratch).expanduser().resolve()
            scratch_path.mkdir(parents=True, exist_ok=True)
            child_env["ASA_TOOL_SCRATCH"] = str(scratch_path)
        else:
            child_env.pop("ASA_TOOL_SCRATCH", None)
        code = _guard_prelude(timeout=timeout, memory_mb=memory_mb) + str(code)
    proc = subprocess.Popen(
        [_python(data_root), "-I", "-c", str(code)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=child_env, cwd=workdir,
        close_fds=True, **spawn_kwargs(),
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_group(proc)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
    result = {
        "ok": (not timed_out and proc.returncode == 0),
        "returncode": proc.returncode,
        "stdout": stdout or "",
        "stderr": stderr or "",
        "timeout": timed_out,
        "timeout_s": timeout,
        "pid": proc.pid,
        "guarded": bool(guard),
    }
    if timed_out:
        raise AsaError("F-320", f"custom tool timed out after {timeout:g}s",
                       {"reason": "TOOL_TIMEOUT", "retryable": True,
                        "timeout_s": timeout, "pid": proc.pid})
    return result


def _kill_group(proc: subprocess.Popen) -> None:
    """Kill the tool and its descendants (POSIX group / Windows tree)."""
    try:
        if terminate_tree(proc.pid, force=True):
            return
    except OSError:
        pass
    try:
        proc.kill()
    except OSError:
        pass


class SandboxTool:
    """Declarative custom tool: code + timeout, executed via :func:`run_python`."""

    def __init__(self, name: str, code: str, *, timeout: float = 30.0,
                 data_root: str | Path | None = None, guard: bool = False,
                 scratch: str | Path | None = None):
        self.name = name
        self.code = code
        self.timeout = timeout
        self.data_root = data_root
        self.guard = guard
        self.scratch = scratch

    def run(self, args: dict | None = None) -> dict:
        code = self.code
        if args:
            import json
            code = f"import json\nARGS = json.loads({json.dumps(json.dumps(args))})\n" + code
        return run_python(code, data_root=self.data_root, timeout=self.timeout,
                          guard=self.guard, scratch=self.scratch)
