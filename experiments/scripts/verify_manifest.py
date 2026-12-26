#!/usr/bin/env python3
"""Verify every file listed in MANIFEST.sha256 (stdlib only).

Run from anywhere:
    python3 scripts/verify_manifest.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "MANIFEST.sha256"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    if not MANIFEST.is_file():
        print("MANIFEST.sha256 not found", file=sys.stderr)
        return 2
    errors = []
    count = 0
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel = line.split("  ", 1)
        path = ROOT / rel
        count += 1
        if not path.is_file():
            errors.append(f"missing: {rel}")
            continue
        actual = digest(path)
        if actual != expected:
            errors.append(f"sha256 mismatch: {rel}")
    if errors:
        print(f"FAIL ({len(errors)} of {count} entries)")
        for item in errors:
            print(" -", item)
        return 1
    print(f"PASS: {count} files verified against MANIFEST.sha256")
    return 0


if __name__ == "__main__":
    sys.exit(main())
