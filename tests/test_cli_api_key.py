"""CLI build API-key lock (t22)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa import cli  # noqa: E402
from asa.core.secrets import encrypt_secret  # noqa: E402

ENV_KEYS = ("ASA_STUDIO_API_KEY", "DEEPSEEK_API_KEY", "ASA_STUDIO_CONFIG")


def _clear_env() -> dict:
    old = {k: os.environ.get(k) for k in ENV_KEYS}
    for k in ENV_KEYS:
        os.environ.pop(k, None)
    return old


def _restore_env(old: dict) -> None:
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def make_npz(path: Path, n_subjects: int = 8) -> None:
    rng = np.random.default_rng(0)
    X, y, sub = [], [], []
    for s in range(n_subjects):
        for k in range(3):
            t = np.arange(400) / 200.0
            label = (s + k) % 2
            amp = 2.0 if label else 0.4
            X.append(amp * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 1, (3, 400)))
            y.append(label)
            sub.append(f"S{s:03d}")
    np.savez(path, X=np.stack(X), labels=np.array(y), subjects=np.array(sub), sfreq=200.0)


def _run(argv) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli.main(argv)
    return code, buf.getvalue()


def _build_args(root: Path, name: str, config: Path | None = None) -> list[str]:
    argv = ["build", "--train", str(root / "all.npz"), "--name", name,
            "--out", str(root / "assets" / name), "--split-mode", "holdout"]
    if config is not None:
        argv += ["--config", str(config)]
    return argv


def main() -> int:
    old = _clear_env()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_npz(root / "all.npz")
            cfg = root / "config.json"
            cfg.write_text("{}", encoding="utf-8")

            # 1) no key -> F-001, no build/asset
            code, out = _run(_build_args(root, "no-key", cfg))
            payload = json.loads(out.strip().splitlines()[-1])
            assert code == 1 and payload["ok"] is False and payload["code"] == "F-001", payload
            assert payload["reason"] == "API_KEY_MISSING", payload
            assert not (root / "assets" / "no-key").exists(), "build must not start without key"

            # 2) env key -> build proceeds
            os.environ["ASA_STUDIO_API_KEY"] = "sk-env-test"
            code, out = _run(_build_args(root, "env-key", cfg))
            payload = json.loads(out.strip().splitlines()[-1])
            assert code == 0 and payload["ok"] is True, payload
            assert payload["api_key_source"] == "env:ASA_STUDIO_API_KEY", payload
            assert (root / "assets" / "env-key" / "asset.json").exists()
            os.environ.pop("ASA_STUDIO_API_KEY", None)

            # 3) DEEPSEEK_API_KEY compatibility
            os.environ["DEEPSEEK_API_KEY"] = "sk-deepseek-test"
            key, source = cli._resolve_api_key(cfg)
            assert key == "sk-deepseek-test" and source == "env:DEEPSEEK_API_KEY"
            os.environ.pop("DEEPSEEK_API_KEY", None)

            # 4) config api_key_enc (encrypted, never plaintext) -> build proceeds
            blob = encrypt_secret("sk-config-test", cfg)
            cfg.write_text(json.dumps({"api_key_enc": blob}), encoding="utf-8")
            key, source = cli._resolve_api_key(cfg)
            assert key == "sk-config-test" and source == "config:api_key_enc", (source, key)
            code, out = _run(_build_args(root, "cfg-key", cfg))
            payload = json.loads(out.strip().splitlines()[-1])
            assert code == 0 and payload["api_key_source"] == "config:api_key_enc", payload

            # 5) explicit offline bypass (documented) still works without a key
            cfg.write_text("{}", encoding="utf-8")
            argv = _build_args(root, "local-only", cfg) + ["--local-only"]
            code, out = _run(argv)
            payload = json.loads(out.strip().splitlines()[-1])
            assert code == 0 and payload["api_key_source"] == "local-only", payload

            # 6) invalid encrypted blob keeps the lock closed (no crash)
            cfg.write_text(json.dumps({"api_key_enc": "openssl:v1:not-base64"}), encoding="utf-8")
            code, out = _run(_build_args(root, "bad-enc", cfg))
            payload = json.loads(out.strip().splitlines()[-1])
            assert code == 1 and payload["code"] == "F-001", payload
            print("CLI API key lock ok: missing/env/deepseek/config/local-only/decrypt-fail")
    finally:
        _restore_env(old)
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
