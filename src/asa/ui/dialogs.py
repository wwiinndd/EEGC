"""Native file/directory pickers for the desktop shell (R57/R70/R85).

The primary backend is pywebview's native dialog (``window.create_file_dialog``).
When the app runs as the development HTTP server, or when pywebview is not
installed, a Tk dialog is used if a display is available; otherwise the call
returns a structured "not available" payload and the UI keeps the manual path
field usable.
"""
from __future__ import annotations

import os
from pathlib import Path

FILE_PURPOSES = {
    "data": ("Data files (*.npz;*.npy;*.edf;*.bdf;*.set;*.csv;*.tsv)",
             "EDF (*.edf)", "BDF (*.bdf)", "EEGLAB SET (*.set)",
             "NumPy (*.npz;*.npy)", "Tables (*.csv;*.tsv)", "All files (*.*)"),
    "labels": ("Label tables (*.csv;*.tsv)", "All files (*.*)"),
    "asset": ("Asset (*.zip)", "All files (*.*)"),
    "knowledge": ("Knowledge pack (*.zip)", "All files (*.*)"),
    "any": ("All files (*.*)",),
}


def _normalise(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, os.PathLike)):
        text = str(value).strip()
        return [text] if text else []
    try:
        return [str(v) for v in value if str(v).strip()]
    except TypeError:
        return []


def _pywebview_dialog(kind: str, *, title: str, purpose: str, window=None,
                      save_filename: str = ""):
    import webview  # imported lazily so headless installs still work

    if kind == "dir":
        dialog_type = webview.FOLDER_DIALOG
    elif kind == "save":
        dialog_type = webview.SAVE_DIALOG
    else:
        dialog_type = webview.OPEN_DIALOG
    file_types = () if kind == "dir" else FILE_PURPOSES.get(purpose, FILE_PURPOSES["any"])
    kwargs = {
        "allow_multiple": kind == "files",
        "file_types": file_types,
        "save_filename": save_filename,
    }
    if window is not None and hasattr(window, "create_file_dialog"):
        return window.create_file_dialog(dialog_type, **kwargs)
    return webview.create_file_dialog(dialog_type, **kwargs)


def _tk_dialog(kind: str, *, title: str, purpose: str, save_filename: str = ""):
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        if kind == "dir":
            value = filedialog.askdirectory(title=title or "选择目录")
        elif kind == "save":
            value = filedialog.asksaveasfilename(
                title=title or "选择保存位置", initialfile=save_filename or "",
                filetypes=[("Zip", "*.zip"), ("All files", "*.*")])
        elif kind == "files":
            value = filedialog.askopenfilenames(
                title=title or "选择文件",
                filetypes=FILE_PURPOSES.get(purpose, FILE_PURPOSES["any"]))
        else:
            value = filedialog.askopenfilename(
                title=title or "选择文件",
                filetypes=FILE_PURPOSES.get(purpose, FILE_PURPOSES["any"]))
        return value
    finally:
        try:
            root.destroy()
        except Exception:  # noqa: BLE001
            pass


def choose_path(kind: str = "file", *, purpose: str = "data", title: str | None = None,
                window=None, backend=None, save_filename: str = "") -> dict:
    """Open a native picker and return ``{ok, path|paths}`` or an error payload.

    ``backend(kind, title=..., file_types=..., save_filename=...)`` can be
    injected by tests; it returns a path/list/None like the pywebview backend.
    """
    if kind not in ("file", "files", "dir", "save"):
        return {"ok": False, "code": "F-001", "message": f"unknown dialog kind: {kind}"}
    try:
        if backend is not None:
            raw = backend(kind, title=title, file_types=FILE_PURPOSES.get(purpose),
                          save_filename=save_filename)
        else:
            try:
                raw = _pywebview_dialog(kind, title=title or "", purpose=purpose,
                                        window=window, save_filename=save_filename)
            except ImportError:
                raw = _tk_dialog(kind, title=title or "", purpose=purpose,
                                 save_filename=save_filename)
    except Exception as exc:  # noqa: BLE001 - headless/no-display must not crash the UI
        return {"ok": False, "cancelled": False, "code": getattr(exc, "code", "F-001"),
                "message": f"无法打开文件选择对话框：{exc}"}
    paths = _normalise(raw)
    if not paths:
        return {"ok": False, "cancelled": True, "code": "F-001", "message": "未选择路径"}
    if kind == "files":
        return {"ok": True, "paths": paths}
    return {"ok": True, "path": paths[0]}


def path_name(path: str) -> str:
    """Display helper: last path component (empty for blank paths)."""
    return Path(path).name if path else ""
