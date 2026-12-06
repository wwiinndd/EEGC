"""Bootstrap launcher for the embedded-CPython Windows build (R95).

Layout of the installed package::

    ASA Studio/
      runtime/            # embeddable CPython + Lib/site-packages (+ app via ._pth)
      app/                # this launcher + the ``asa`` package
      asa-studio.cmd      # console/debug launcher
      version.json        # stages manifest (files + sha256)

The launcher must not write next to the installation (R49/R86: no
``__pycache__``/logs outside the data root and the user config).  It therefore
sets ``dont_write_bytecode``/env flags before importing the application, and the
packaging build runs every Python process with ``-B``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _app_dir() -> Path:
    return Path(__file__).resolve().parent


def _runtime_dir() -> Path:
    return _app_dir().parent / "runtime"


def bootstrap() -> None:
    app_dir = _app_dir()
    runtime = _runtime_dir()
    sys.dont_write_bytecode = True
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    os.environ.setdefault("PYTHONUTF8", "1")
    # Tool venvs (R95.3) must use the bundled interpreter, never a user Python.
    if (runtime / "python.exe").exists():
        os.environ.setdefault("ASA_RUNTIME_PYTHON", str(runtime / "python.exe"))
    if str(app_dir) not in sys.path:
        sys.path.insert(0, str(app_dir))


def main(argv=None) -> int:
    bootstrap()
    from asa.ui.app import main as app_main

    return app_main(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
