"""Windows compatibility: static POSIX-audit + cross-platform process helpers (R95)."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from asa.core import process  # noqa: E402


def test_static_audit():
    """No direct POSIX-only API may remain outside ``core/process.py``."""
    res = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_windows_compat.py"),
         "--root", str(ROOT)],
        capture_output=True, text=True, timeout=60,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "WINDOWS_COMPAT OK" in res.stdout, res.stdout
    print("static windows-compat audit ok:", res.stdout.strip().splitlines()[-1])


def test_process_helpers():
    assert process.process_exists(os.getpid())
    assert not process.process_exists(-1)
    assert not process.process_exists(10 ** 9), "unlikely pid must not exist"
    token = process.process_start_token(os.getpid())
    if not process.IS_WINDOWS:
        assert token is not None, "POSIX start token must be available"

    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        **process.spawn_kwargs(),
    )
    try:
        time.sleep(0.3)
        assert process.process_exists(child.pid), "spawned child must be alive"
        assert process.process_start_token(child.pid) is not None
        if not process.IS_WINDOWS:
            # start_new_session makes the child its own group leader
            assert process.process_group(child.pid) == child.pid
            assert process.own_process_group() == os.getpgrp()
        else:
            assert process.process_group(child.pid) is None
        assert process.terminate_tree(child.pid), "terminate_tree must report success"
        child.wait(timeout=10)
        time.sleep(0.3)
        assert not process.process_exists(child.pid), "child must be gone after tree kill"
    finally:
        if child.poll() is None:
            child.kill()
    print(f"process helpers ok (platform={'win32' if process.IS_WINDOWS else 'posix'})")


def main() -> int:
    test_static_audit()
    test_process_helpers()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
