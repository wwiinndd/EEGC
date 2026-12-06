"""Dev HTTP server: static web UI + /api/<method> mapping to AppService.

The HTTP transport is a thin shell around :mod:`asa.ui.rpc` — the same
``RPC_SPEC``/``dispatch`` table the pywebview ``js_api`` bridge uses (T7).  That
is what keeps ``inspect(path)``/``decide_approval(...)`` scalar parameters and
new RPCs like ``export_preprocess_and_reset`` correct on both transports.
"""
from __future__ import annotations

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .rpc import RPC_SPEC, dispatch, is_read_only
from .service import AppService

WEB_DIR = Path(__file__).parent / "web"
SERVICE = None

#: Backwards-compatible view of the spec: RPCs that accept a request dict.
PAYLOAD_METHODS = frozenset(name for name, spec in RPC_SPEC.items() if spec.payload)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet
        pass

    def _json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def _method_name(path: str) -> str:
        name = path.split("?", 1)[0]
        if not name.startswith("/api/"):
            return ""
        return name[len("/api/"):].strip("/")

    def do_GET(self):
        name = self._method_name(self.path)
        if name and is_read_only(name):
            self._json(dispatch(SERVICE, name, {}))
            return
        self._static()

    def do_POST(self):
        name = self._method_name(self.path)
        if not name:
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length).decode() or "{}")
        except json.JSONDecodeError:
            payload = {}
        try:
            result = dispatch(SERVICE, name, payload)
        except KeyError:
            self.send_error(404)
            return
        except Exception as exc:  # noqa: BLE001
            self._json({"ok": False, "message": str(exc)}, 500)
            return
        self._json(result)

    def _static(self):
        rel = self.path.split("?", 1)[0].lstrip("/") or "index.html"
        path = (WEB_DIR / rel).resolve()
        if not str(path).startswith(str(WEB_DIR.resolve())) or not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(str(path))[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        # t18: never serve a stale UI from the dev server / WebView cache.
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        self.wfile.write(data)


def run(host="127.0.0.1", port=8766, config_path=None, service=None):
    global SERVICE
    owned = service is None
    SERVICE = service or AppService(config_path)
    if owned:
        SERVICE.start()
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"ASA Studio UI: http://{host}:{port}")
    try:
        httpd.serve_forever()
    finally:
        if owned:
            SERVICE.close()
        httpd.server_close()
