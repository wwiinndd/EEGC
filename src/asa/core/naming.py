"""Asset naming: user-provided name + automatic version suffix (R33).

The user always types the asset name; an existing directory is never
overwritten. ``-v2``, ``-v3`` ... is appended instead (R33 §4, R41 §2).
"""
from __future__ import annotations

import re
from pathlib import Path

from .errors import AsaError

_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
_SPACES = re.compile(r"\s+")


def sanitize_asset_name(name: str | None) -> str:
    """Return a filesystem-safe asset name; user input is mandatory."""
    if name is None or not str(name).strip():
        raise AsaError("F-001", "asset name is required", {"reason": "INPUT_INVALID"})
    cleaned = _SPACES.sub("-", str(name).strip())
    cleaned = _UNSAFE.sub("-", cleaned).strip(".-")
    if not cleaned or cleaned in (".", ".."):
        raise AsaError("F-001", f"invalid asset name: {name!r}", {"reason": "INPUT_INVALID"})
    return cleaned


def version_suffix_path(path: str | Path) -> Path:
    """``assets/demo`` -> ``assets/demo-v2`` (next free version)."""
    path = Path(path)
    if not path.exists():
        return path
    m = re.match(r"^(.*)-v(\d+)$", path.name)
    if m:
        base, version = m.group(1), int(m.group(2))
    else:
        base, version = path.name, 1
    while True:
        version += 1
        candidate = path.parent / f"{base}-v{version}"
        if not candidate.exists():
            return candidate


def next_asset_dir(assets_root: str | Path, name: str) -> Path:
    """Resolve ``<assets_root>/<sanitized name>`` and add ``-vN`` if taken."""
    root = Path(assets_root)
    return version_suffix_path(root / sanitize_asset_name(name))


def version_suffix(path: str | Path) -> str:
    """``assets/demo-v2`` -> ``-v2`` (``""`` for the first version)."""
    m = re.search(r"(-v\d+)$", Path(path).name)
    return m.group(1) if m else ""


def asset_version(path: str | Path, base: str = "1.0.0") -> str:
    """Asset ``version`` derived from the ``-vN`` directory suffix (R67).

    The first build is ``1.0.0``; ``name-v2`` is ``1.0.1`` and so on, so the
    manifest version and the on-disk suffix can never drift apart.
    """
    suffix = version_suffix(path)
    if not suffix:
        return base
    n = int(suffix[2:])
    major, minor, patch = (int(p) for p in base.split(".")[:3])
    return f"{major}.{minor}.{patch + max(0, n - 1)}"

