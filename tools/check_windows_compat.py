#!/usr/bin/env python3
"""Static Windows-compatibility audit for studio-v2 (R95).

Fails when application code calls a POSIX-only API directly.  All process
primitives must go through ``src/asa/core/process.py`` so Windows and POSIX
take the same code path.

Usage:
    python tools/check_windows_compat.py [--root DIR]

Exit code 0 = clean, 1 = violations.  A line may opt out with the marker
``# windows-compat: allow``.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

#: pattern -> why / replacement
FORBIDDEN = {
    r"\bsignal\.SIGKILL\b": "SIGKILL does not exist on Windows; use asa.core.process",
    r"\bos\.killpg\b": "no process groups on Windows; use asa.core.process.terminate_tree",
    r"\bos\.getpgid\b": "no process groups on Windows; use asa.core.process.process_group",
    r"\bos\.getpgrp\b": "no process groups on Windows; use asa.core.process.own_process_group",
    r"\bos\.kill\(\s*[^,\n)]+,\s*0\s*\)": "os.kill(pid, 0) TERMINATES the process on Windows; use process_exists",
    r"\bstart_new_session\s*=": "POSIX-only Popen kwarg; use asa.core.process.spawn_kwargs()",
    r"^\s*import\s+resource\b": "resource is POSIX-only; guard it (agents/sandbox.py prelude)",
    r"^\s*from\s+resource\b": "resource is POSIX-only; guard it",
    r"\bos\.fork\(": "fork is POSIX-only",
    r"\bos\.setuid\(": "POSIX-only",
    r"\bos\.getuid\(": "POSIX-only",
    r"\bstatvfs\b": "use shutil.disk_usage",
    r"\bfcntl\b": "POSIX-only",
    r"\btermios\b": "POSIX-only",
    r"\bpreexec_fn\s*=": "POSIX-only Popen kwarg",
}

#: Files allowed to use POSIX APIs (they implement the platform layer).
ALLOW_FILES = {
    "src/asa/core/process.py",
}

ALLOW_MARKER = "windows-compat: allow"


def scan(root: Path) -> list[tuple[str, int, str, str]]:
    violations: list[tuple[str, int, str, str]] = []
    src = root / "src" / "asa"
    for path in sorted(src.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(root).as_posix()
        if rel in ALLOW_FILES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for line_no, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or ALLOW_MARKER in line:
                continue
            for pattern, why in FORBIDDEN.items():
                if re.search(pattern, line):
                    violations.append((rel, line_no, line.strip(), why))
                    break
    return violations


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = ap.parse_args(argv)
    root = Path(args.root)
    violations = scan(root)
    if not violations:
        print("WINDOWS_COMPAT OK: no direct POSIX-only API in src/asa")
        return 0
    print("WINDOWS_COMPAT FAILED — move these through src/asa/core/process.py:")
    for rel, line_no, code, why in violations:
        print(f"  {rel}:{line_no}: {why}")
        print(f"      {code}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
