"""Desktop entry: pywebview; falls back to the dev HTTP server (R85/R95).

Usage::

    python -m asa.ui.app              # native window
    python -m asa.ui.app --serve      # local HTTP UI (browser)
    python -m asa.ui.app --serve --port 8766
    python -m asa.ui.app --smoke      # packaging smoke: import + runtime checks

Packaged Windows builds use the embedded CPython launcher (``app/launcher.py``),
which calls :func:`main` with the same arguments.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .api import Api
from .service import AppService
from .shutdown import closing_guard


def _serve(service: AppService, port: int) -> int:
    from .server import run
    run(config_path=service.config_path, port=port, service=service)
    return 0


def _pywebview_status() -> dict:
    try:
        import webview  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - optional dependency / headless box
        return {"available": False, "error": str(exc)}
    return {"available": True, "version": getattr(webview, "__version__", None)}


def _smoke() -> int:
    """Headless smoke used by the installer/packaging build (no GUI, no writes)."""
    from .. import __version__

    from .webview2 import detect as detect_webview2

    info = {
        "schema": "asa.smoke/v1",
        "ok": True,
        "app_version": __version__,
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": sys.platform,
        "pywebview": _pywebview_status(),
        "webview2": detect_webview2(),
    }
    print(json.dumps(info, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--smoke" in argv:
        return _smoke()

    port = 8766
    if "--port" in argv:
        try:
            port = int(argv[argv.index("--port") + 1])
        except (ValueError, IndexError):
            print("invalid --port", file=sys.stderr)
            return 2
    web = Path(__file__).parent / "web" / "index.html"
    service = AppService()
    service.start()  # R96: startup reaper + resident watchdog
    try:
        if "--serve" in argv:
            return _serve(service, port)

        # R95: on Windows the desktop window needs the WebView2 runtime.  Check
        # before importing/creating the window; if missing, explain and fall back
        # to the local browser UI instead of crashing at pywebview start.
        from .webview2 import detect as detect_webview2, guidance as webview2_guidance

        status = detect_webview2()
        if status.get("supported") and not status.get("available"):
            print(webview2_guidance(status), file=sys.stderr)
            print("falling back to the local HTTP UI", file=sys.stderr)
            return _serve(service, port)

        try:
            import webview
        except Exception:  # noqa: BLE001 - pywebview is optional on headless/Linux boxes
            print("pywebview not available, falling back to the local HTTP UI", file=sys.stderr)
            return _serve(service, port)
        window = webview.create_window("ASA Studio", str(web), js_api=Api(service),
                                       width=1180, height=820)
        service.dialog_window = window
        # R96.2: closing while a job runs asks "cancel job / keep waiting".
        try:
            window.events.closing += lambda: closing_guard(service, window)
        except Exception:  # noqa: BLE001 - older pywebview builds have no closing event
            pass
        try:
            webview.start()
        except Exception as exc:  # noqa: BLE001 - missing WebView2/GTK backend
            print(f"pywebview failed to start ({exc}); falling back to the local HTTP UI",
                  file=sys.stderr)
            return _serve(service, port)
        return 0
    finally:
        service.close()  # R96.2 normal shutdown: interrupted/cleanup + watchdog exit


if __name__ == "__main__":
    raise SystemExit(main())
