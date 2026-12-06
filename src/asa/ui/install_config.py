"""Installer helper: apply the data root chosen in the setup wizard.

Run with the installed embedded runtime (stdlib only, no package imports)::

    runtime\\python.exe -B app\\asa\\ui\\install_config.py --data-root "D:\\EEG\\ASAStudio"

It merges ``data_root`` into the per-user config (preserving the API key and all
other settings), creates the directory, and prints one JSON line.  The uninstall
helper (``uninstall_data.py``) reads the same config path, so the installer, the
application and the uninstaller always agree on where user data lives.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def config_path() -> Path:
    override = os.environ.get("ASA_STUDIO_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".config" / "asa-studio-v2" / "config.json"


def set_data_root(raw: str) -> dict:
    path = config_path()
    text = raw.strip().strip('"')
    if not text:
        raise ValueError("empty data root")
    root = Path(text).expanduser()
    if not root.is_absolute():
        raise ValueError(f"data root must be an absolute path: {text!r}")
    settings = {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            settings = loaded
    except (OSError, ValueError):
        settings = {}
    root.mkdir(parents=True, exist_ok=True)
    settings["data_root"] = str(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    tmp.replace(path)
    return {"ok": True, "config": str(path), "data_root": str(root)}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--data-root" not in argv:
        print(json.dumps({"ok": False, "message": "usage: --data-root <path>"},
                         ensure_ascii=False))
        return 2
    idx = argv.index("--data-root")
    if idx + 1 >= len(argv):
        print(json.dumps({"ok": False, "message": "missing --data-root value"},
                         ensure_ascii=False))
        return 2
    try:
        result = set_data_root(argv[idx + 1])
    except (OSError, ValueError) as exc:
        print(json.dumps({"ok": False, "message": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
