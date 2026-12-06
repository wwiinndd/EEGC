from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def _band_powers(X: np.ndarray, sfreq: float) -> np.ndarray:
    n, c, t = X.shape
    freqs = np.fft.rfftfreq(t, d=1.0 / sfreq)
    spec = np.abs(np.fft.rfft(X * np.hanning(t), axis=-1)) ** 2
    out = np.zeros((n, c, len(BANDS)))
    for i, (lo, hi) in enumerate(BANDS.values()):
        mask = (freqs >= lo) & (freqs < hi)
        out[:, :, i] = spec[:, :, mask].mean(axis=2) if mask.any() else 1e-12
    return out


def bandpower_meanstd(X: np.ndarray, sfreq: float, **_) -> np.ndarray:
    bp = _band_powers(X, sfreq)
    logp = np.log10(bp + 1e-12)
    feats = [logp.mean(axis=1), logp.std(axis=1), np.log10(bp.sum(axis=2).mean(axis=1, keepdims=True) + 1e-12)]
    return np.concatenate(feats, axis=1)


def bandpower5(X: np.ndarray, sfreq: float, **_) -> np.ndarray:
    bp = _band_powers(X, sfreq)
    return np.log10(bp + 1e-12).reshape(len(X), -1)


def total_power(X: np.ndarray, sfreq: float, **_) -> np.ndarray:
    bp = _band_powers(X, sfreq)
    return np.log10(bp.sum(axis=2) + 1e-12)


def spectral_edge(X: np.ndarray, sfreq: float, edge: float = 0.95, **_) -> np.ndarray:
    n, c, t = X.shape
    freqs = np.fft.rfftfreq(t, d=1.0 / sfreq)
    spec = np.abs(np.fft.rfft(X * np.hanning(t), axis=-1)) ** 2
    cum = np.cumsum(spec, axis=-1)
    total = cum[:, :, -1:]
    idx = np.argmax(cum >= edge * total, axis=-1)
    return freqs[idx]


def spectral_slope(X: np.ndarray, sfreq: float, **_) -> np.ndarray:
    n, c, t = X.shape
    freqs = np.fft.rfftfreq(t, d=1.0 / sfreq)
    mask = (freqs >= 1.0) & (freqs <= min(40.0, sfreq / 2))
    spec = np.abs(np.fft.rfft(X * np.hanning(t), axis=-1)) ** 2
    lf = np.log10(freqs[mask] + 1e-12)
    out = np.zeros((n, c))
    for i in range(n):
        for j in range(c):
            y = np.log10(spec[i, j, mask] + 1e-12)
            out[i, j] = np.polyfit(lf, y, 1)[0]
    return out


def precomputed(X: np.ndarray, sfreq: float | None = None, **_) -> np.ndarray:
    """Pass through precomputed features (feature-cache assets only).

    Feature-cache assets start in feature space: the apply input is an array of
    shape ``(n, 1, dim)`` (one row per unit, one synthetic channel) and this
    function returns ``X[:, 0, :]`` as ``(n, dim)``.  It is *not* valid for raw
    EEG windows — assets using it declare ``compat.raw_eeg=false``.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[1] != 1:
        raise ValueError(
            f"precomputed expects X (n, 1, dim); got shape {X.shape}"
        )
    return X[:, 0, :]


FEATURES = {
    "bandpower_meanstd": bandpower_meanstd,
    "bandpower5": bandpower5,
    "total_power": total_power,
    "spectral_edge": spectral_edge,
    "spectral_slope": spectral_slope,
    "precomputed": precomputed,
}


_ASSET_FEATURE_CACHE: dict[tuple[str, str], object] = {}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_asset_feature(asset_dir: str | Path, name: str):
    """Load a task-specific feature tool shipped inside an asset package.

    Task-specific extractors are *not* built into the software (toolpack rule
    R72/R73: common tools live in the app, build-generated tools live in the
    asset package).  A package declares them in ``method.tools`` with a
    relative ``module`` path and a ``sha256``; this loader verifies the hash
    before importing the code from the asset directory.
    """
    root = Path(asset_dir)
    asset_json = root / "asset.json"
    if not asset_json.is_file():
        raise ValueError(f"asset.json not found for feature tool: {root}")
    raw = json.loads(asset_json.read_text(encoding="utf-8"))
    tools = ((raw.get("method") or {}).get("tools") or [])
    entry = next((t for t in tools
                  if str(t.get("id")) == str(name) and t.get("kind") == "feature"), None)
    if entry is None:
        raise ValueError(f"asset does not declare feature tool {name!r}: {root}")
    rel = str(entry.get("module") or "").replace("\\", "/")
    if not rel.startswith("tools/") or ".." in Path(rel).parts:
        raise ValueError(f"feature tool module must live under tools/: {rel!r}")
    module_path = (root / rel).resolve()
    try:
        module_path.relative_to(root.resolve())
    except ValueError:
        raise ValueError(f"feature tool module escapes asset package: {rel!r}") from None
    if not module_path.is_file():
        raise ValueError(f"feature tool module missing: {module_path}")
    expected = str(entry.get("sha256") or "")
    actual = _sha256_file(module_path)
    if not expected or actual != expected:
        raise ValueError(f"feature tool sha256 mismatch for {name!r}: "
                         f"asset={expected or '<missing>'} file={actual}")
    key = (str(module_path), actual)
    cached = _ASSET_FEATURE_CACHE.get(key)
    if cached is not None:
        return cached
    mod_name = f"asa_asset_tool_{name}_{actual[:12]}"
    spec = importlib.util.spec_from_file_location(mod_name, module_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load feature tool module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # keep the asset package free of __pycache__
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    callable_name = str(entry.get("callable") or name)
    fn = getattr(module, callable_name, None)
    if not callable(fn):
        raise ValueError(f"feature tool {name!r} has no callable {callable_name!r}")
    _ASSET_FEATURE_CACHE[key] = fn
    return fn


def extract_features(X: np.ndarray, sfreq: float, name: str, params: dict | None = None,
                     *, asset_dir: str | Path | None = None) -> np.ndarray:
    if name in FEATURES:
        return FEATURES[name](X, sfreq, **(params or {}))
    if asset_dir is not None:
        return resolve_asset_feature(asset_dir, name)(X, sfreq, **(params or {}))
    raise ValueError(f"unknown feature tool: {name}")
