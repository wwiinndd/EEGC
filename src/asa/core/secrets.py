"""API key storage: DPAPI on Windows, openssl AES-256 on POSIX.

No third-party crypto dependency. The key file is a local secret; ciphertext is
stored in config as ``api_key_enc`` (``dpapi:v1:`` or ``openssl:v1:``).
"""
from __future__ import annotations

import base64
import os
import secrets
import subprocess
import sys
from pathlib import Path

PREFIX = {"dpapi": "dpapi:v1:", "openssl": "openssl:v1:"}


def _keyfile(config_path: Path) -> Path:
    p = Path(config_path).parent / "secret.key"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(secrets.token_bytes(32))
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
    return p


def _dpapi(data: bytes, protect: bool) -> bytes:
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    buf = ctypes.create_string_buffer(data)
    inb = Blob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    out = Blob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    fn = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    # Explicit prototypes: defaults truncate pointers/booleans on 64-bit Windows.
    fn.argtypes = [ctypes.POINTER(Blob), wintypes.LPCWSTR, ctypes.POINTER(Blob),
                   ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD,
                   ctypes.POINTER(Blob)]
    fn.restype = wintypes.BOOL
    if not fn(ctypes.byref(inb), None, None, None, None, 0, ctypes.byref(out)):
        raise OSError(f"DPAPI call failed (err={ctypes.get_last_error()})")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
        kernel32.LocalFree.restype = wintypes.HLOCAL
        kernel32.LocalFree(ctypes.cast(out.pbData, wintypes.HLOCAL))


def encrypt_secret(plain: str, config_path: Path) -> str:
    if not plain:
        return ""
    raw = plain.encode()
    if sys.platform.startswith("win"):
        return PREFIX["dpapi"] + base64.b64encode(_dpapi(raw, True)).decode()
    kf = _keyfile(config_path)
    proc = subprocess.run(
        ["openssl", "enc", "-aes-256-cbc", "-pbkdf2", "-salt", "-pass", f"file:{kf}"],
        input=raw, capture_output=True,
    )
    if proc.returncode != 0:
        raise OSError(f"openssl encrypt failed: {proc.stderr.decode('utf-8', 'replace')[:200]}")
    return PREFIX["openssl"] + base64.b64encode(proc.stdout).decode()


def decrypt_secret(blob: str, config_path: Path) -> str:
    if not blob:
        return ""
    if blob.startswith(PREFIX["dpapi"]):
        return _dpapi(base64.b64decode(blob[len(PREFIX["dpapi"]):]), False).decode()
    if blob.startswith(PREFIX["openssl"]):
        kf = _keyfile(config_path)
        proc = subprocess.run(
            ["openssl", "enc", "-d", "-aes-256-cbc", "-pbkdf2", "-pass", f"file:{kf}"],
            input=base64.b64decode(blob[len(PREFIX["openssl"]):]), capture_output=True,
        )
        if proc.returncode != 0:
            raise OSError(f"openssl decrypt failed: {proc.stderr.decode('utf-8', 'replace')[:200]}")
        return proc.stdout.decode()
    raise ValueError("unknown secret encoding")
