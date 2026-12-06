"""Uninstall helper: report and optionally purge ASA Studio user data.

Run with the installed embedded runtime (stdlib only, no package imports)::

    runtime\\python.exe -B app\\asa\\ui\\uninstall_data.py --info <out.txt>
    runtime\\python.exe -B app\\asa\\ui\\uninstall_data.py --purge <config_dir> <data_root>

``--info`` writes a tiny ``key=value`` file the Inno Setup uninstaller can read
(it has no JSON parser): ``config_dir``, ``data_root``, and ``exists`` flags.
``--purge`` deletes only the two paths given on the command line, after refusing
anything that looks like a system/home/installation root.

Design: uninstall must never guess more than the app itself would.  The config
path mirrors ``asa.ui.service.default_config_path`` (``ASA_STUDIO_CONFIG`` can
override it) and the data root is the configured ``data_root`` or
``~/ASAStudio`` — exactly what the application reads.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

CONFIG_DIRNAME = "asa-studio-v2"


def config_path() -> Path:
    override = os.environ.get("ASA_STUDIO_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / CONFIG_DIRNAME / "config.json"


def read_config() -> dict:
    path = config_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def data_root() -> Path:
    raw = read_config().get("data_root")
    if isinstance(raw, str) and raw.strip():
        return Path(raw).expanduser()
    return Path.home() / "ASAStudio"


def _forbidden(path: Path) -> str | None:
    """Return a reason when deleting ``path`` would be obviously unsafe."""
    try:
        resolved = path.resolve(strict=False)
    except OSError:
        resolved = path
    home = Path.home().resolve(strict=False)
    parts = resolved.parts
    if resolved == Path(resolved.anchor):
        return "refusing to delete a drive root"
    if resolved == home or resolved == Path.home():
        return "refusing to delete the user home directory"
    if len(parts) < 2:
        return "refusing to delete a top-level directory"
    protected = {
        Path(os.environ.get("WINDIR", r"C:\Windows")).resolve(strict=False),
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")).resolve(strict=False),
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")).resolve(strict=False),
        Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local"))).resolve(strict=False)
        / "Programs" / "ASA Studio",
    }
    if resolved in protected:
        return "refusing to delete a protected system directory"
    return None


def purge(paths: list[Path]) -> dict:
    removed, skipped, errors = [], [], []
    for path in paths:
        reason = _forbidden(path)
        if reason:
            errors.append({"path": str(path), "error": reason})
            continue
        if not path.exists():
            skipped.append(str(path))
            continue
        try:
            shutil.rmtree(path)
            removed.append(str(path))
        except OSError as exc:
            errors.append({"path": str(path), "error": f"{exc.__class__.__name__}: {exc}"})
    return {"ok": not errors, "removed": removed, "skipped": skipped, "errors": errors}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--info" in argv:
        idx = argv.index("--info")
        out = Path(argv[idx + 1]) if len(argv) > idx + 1 else None
        cfg = config_path()
        root = data_root()
        payload = {
            "config_dir": str(cfg.parent),
            "config_file": str(cfg),
            "config_exists": "1" if cfg.exists() else "0",
            "data_root": str(root),
            "data_exists": "1" if root.exists() else "0",
        }
        # Keep the key lines stable and easy for Inno Setup to parse.
        text = "".join(f"{k}={v}\n" for k, v in payload.items())
        if out is not None:
            out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return 0
    if "--purge" in argv:
        idx = argv.index("--purge")
        targets = [Path(p) for p in argv[idx + 1:]]
        if not targets:
            print("no paths to purge", file=sys.stderr)
            return 2
        result = purge(targets)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["ok"] else 1
    print("usage: uninstall_data.py --info <file> | --purge <dir> [<dir> ...]",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
