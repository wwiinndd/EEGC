#!/usr/bin/env python3
"""Regenerate MANIFEST.sha256 after editing package files (stdlib only)."""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "MANIFEST.sha256"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    files = sorted(
        p for p in ROOT.rglob("*")
        if p.is_file() and p != OUT and p.name != "MANIFEST.sha256"
    )
    lines = [f"{digest(p)}  {p.relative_to(ROOT).as_posix()}" for p in files]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(files)} files)")


if __name__ == "__main__":
    main()
