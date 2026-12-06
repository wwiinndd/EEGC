"""WebView2 runtime detection (R85/R95).

The desktop shell is pywebview; on Windows pywebview uses the EdgeChromium
backend, which needs the **Microsoft Edge WebView2 Runtime**.  Windows 10/11
normally ship it (or Edge installs it), but a clean/offline machine may not.

Detection is best-effort and side-effect free (no writes, no network):

1. registry: ``EdgeUpdate\\Clients\\{F3017226-...}`` ``pv`` under HKLM
   (including WOW6432Node) and HKCU;
2. files: ``msedgewebview2.exe`` under the usual install roots.

``detect()`` returns a JSON-friendly dict; ``guidance()`` returns the text shown
when the runtime is missing.  The Inno Setup installer performs the same check
before first launch and offers the download page; ``asa.ui.app`` also checks at
startup and degrades to the local HTTP UI instead of crashing.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

#: Edge WebView2 Runtime client id (registry key under EdgeUpdate\\Clients).
WEBVIEW2_CLIENT_ID = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
WEBVIEW2_CLIENT_KEY = rf"Microsoft\EdgeUpdate\Clients\{WEBVIEW2_CLIENT_ID}"
#: Microsoft's download page (also used by the Inno Setup prompt).
WEBVIEW2_DOWNLOAD_URL = "https://developer.microsoft.com/microsoft-edge/webview2/"

_REGISTRY_PATHS = (
    rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_CLIENT_ID}",
    rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_CLIENT_ID}",
    rf"Software\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_CLIENT_ID}",
)
_EMPTY_VERSIONS = {"", "0.0.0.0", "0.0.0"}


def _default_registry_lookup(path: str) -> str | None:
    """Return the ``pv`` value for ``path`` or None (Windows only)."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except Exception:  # noqa: BLE001 - non-Windows / restricted builds
        return None
    roots = (getattr(winreg, "HKEY_LOCAL_MACHINE", None), getattr(winreg, "HKEY_CURRENT_USER", None))
    for root in roots:
        if root is None:
            continue
        try:
            with winreg.OpenKey(root, path) as key:
                value, _kind = winreg.QueryValueEx(key, "pv")
        except OSError:
            continue
        text = str(value or "").strip()
        if text not in _EMPTY_VERSIONS:
            return text
    return None


def _default_roots():
    roots = []
    for env_name in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
        value = os.environ.get(env_name)
        if value:
            roots.append(Path(value) / "Microsoft" / "EdgeWebView" / "Application")
    return roots


def _scan_files(roots) -> tuple[str | None, str | None]:
    """Return (version, path) of the newest ``msedgewebview2.exe`` found."""
    best: tuple[tuple[int, ...], str, str] | None = None
    for root in roots:
        try:
            candidates = list(Path(root).glob("*/msedgewebview2.exe"))
        except OSError:
            continue
        for exe in candidates:
            version = exe.parent.name
            try:
                parts = tuple(int(p) for p in version.split(".") if p.isdigit())
            except ValueError:
                parts = ()
            if best is None or (parts, str(exe)) > (best[0], best[1]):
                best = (parts, version, str(exe))
    if best is None:
        return None, None
    return best[1], best[2]


def detect(*, platform: str | None = None, registry_lookup=None, roots=None,
           env=None) -> dict:
    """Detect the WebView2 runtime without writing anything.

    Parameters are injectable so the behaviour can be tested headlessly
    (the test suite supplies a fake registry/roots on Linux).
    """
    platform = platform or sys.platform
    result = {
        "schema": "asa.webview2/v1",
        "platform": platform,
        "supported": platform == "win32",
        "available": None,
        "version": None,
        "source": None,
        "download_url": WEBVIEW2_DOWNLOAD_URL,
        "reason": None,
    }
    if platform != "win32":
        result["reason"] = "WebView2 is Windows-only; pywebview uses GTK/Qt on this platform"
        return result

    lookup = registry_lookup or _default_registry_lookup
    for path in _REGISTRY_PATHS:
        try:
            version = lookup(path)
        except Exception:  # noqa: BLE001 - a broken registry must not crash startup
            version = None
        if version and version not in _EMPTY_VERSIONS:
            result.update(available=True, version=version, source="registry")
            return result

    if roots is None:
        roots = _default_roots()
    version, exe = _scan_files(roots)
    if exe:
        result.update(available=True, version=version, source="files", path=exe)
        return result

    result.update(available=False, reason="Microsoft Edge WebView2 Runtime is not installed")
    return result


def guidance(result: dict | None = None) -> str:
    """Human-readable instructions when WebView2 is missing (installer/startup)."""
    result = result or detect()
    if not result.get("supported"):
        return ""
    if result.get("available"):
        return ""
    return (
        "未检测到 Microsoft Edge WebView2 运行时。\n"
        "请安装 WebView2 Runtime 后重新启动 ASA Studio：\n"
        f"{WEBVIEW2_DOWNLOAD_URL}\n"
        "（Windows 10/11 通常已自带；也可在安装包中勾选安装。）\n"
        "临时替代：应用会降级为本地浏览器界面（--serve），功能不受影响。"
    )
