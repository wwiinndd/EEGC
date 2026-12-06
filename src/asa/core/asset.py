from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from .adaptation import adaptation_requires_batch
from .errors import AsaError


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Asset:
    path: Path
    raw: dict
    model_path: Path
    model_sha256: str

    @property
    def asset_id(self) -> str:
        return self.raw.get("asset_id", self.path.parent.name)

    @property
    def version(self) -> str:
        return str(self.raw.get("version", "0"))

    @property
    def asset_class(self) -> str:
        return self.raw.get("asset_class", "full")

    @property
    def labels(self) -> dict:
        return self.raw.get("task", {}).get("labels", {})

    @property
    def unit(self) -> str:
        """Evaluation unit from ``task.unit`` (R35/R58; legacy -> recording)."""
        value = self.raw.get("task", {}).get("unit")
        return str(value or "recording")

    @property
    def label_names(self) -> dict[str, str]:
        """Class-code -> display-name map (R58; falls back to identity codes)."""
        out = {}
        for code, name in (self.labels or {}).items():
            out[str(code)] = str(name if name is not None else code)
        return out

    @property
    def features(self) -> str:
        return self.raw.get("method", {}).get("features", "bandpower_meanstd")

    @property
    def feature_dim(self) -> int:
        return int(self.raw.get("method", {}).get("feature_dim", 0))

    @property
    def method_tools(self) -> list[dict]:
        """R73 ``method.tools`` entries (old assets without it -> ``[]``)."""
        tools = self.raw.get("method", {}).get("tools") or []
        return [dict(t) for t in tools if isinstance(t, dict)]

    @property
    def fitted(self) -> dict:
        """``fitted`` block; legacy assets may omit it or set it to null."""
        value = self.raw.get("fitted")
        return dict(value) if isinstance(value, dict) else {}

    @property
    def weights_summary(self) -> dict:
        """R73 weight summary (params/layers/feature dim); legacy -> ``{}``."""
        value = self.fitted.get("weights_summary")
        return dict(value) if isinstance(value, dict) else {}

    @property
    def adaptation(self) -> dict:
        return self.raw.get("adaptation") or {"kind": "none"}

    @property
    def requires_batch(self) -> bool:
        feature_scope = str(((self.raw.get("method") or {}).get("feature_scope")) or "unit")
        return (feature_scope == "batch"
                or bool(self.adaptation.get("requires_batch", False))
                or adaptation_requires_batch(self.adaptation))

    @property
    def apply_modes(self) -> list[str]:
        """Modes the asset supports (R94: batch-only for adaptive assets)."""
        return ["batch"] if self.requires_batch else ["batch", "single", "segment"]

    @property
    def sampling_rate_hz(self) -> float | None:
        v = self.raw.get("compat", {}).get("sampling_rate_hz")
        return float(v) if v is not None else None

    @property
    def window_s(self) -> float | None:
        v = self.raw.get("compat", {}).get("window_s")
        return float(v) if v is not None else None

    @property
    def step_s(self) -> float | None:
        v = self.raw.get("compat", {}).get("step_s")
        return float(v) if v is not None else self.window_s


def load_asset(path: str | Path, *, require_full: bool = True) -> Asset:
    """Load and validate ``asset.json``.

    ``require_full=False`` also accepts ``asset_class="preprocessing"`` (no
    model); it is used by the preprocessing-only backend (R52.1: a ``full``
    asset may be used for preprocessing too, keeping only its spec).
    """
    path = Path(path)
    if path.is_dir():
        path = path / "asset.json"
    if not path.exists():
        raise AsaError("F-273", f"asset.json not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise AsaError("F-273", f"invalid asset.json: {exc}") from exc
    if raw.get("schema_version") != "asa.asset/v1":
        raise AsaError("F-273", f"unsupported asset schema: {raw.get('schema_version')}")
    asset_class = raw.get("asset_class", "full")
    if asset_class not in ("full", "preprocessing"):
        raise AsaError("F-273", f"unsupported asset_class: {asset_class}")
    if require_full and asset_class != "full":
        raise AsaError("F-273", "only full assets can predict (preprocessing assets cannot)")
    fitted = raw.get("fitted") or {}
    model_path = path.parent / fitted.get("model_file", "model.joblib")
    model_sha = ""
    if asset_class == "full":
        if not model_path.exists():
            raise AsaError("F-273", f"model file not found: {model_path}")
        model_sha = _sha256(model_path)
    else:
        model_path = path.parent
    return Asset(path=path, raw=raw, model_path=model_path, model_sha256=model_sha)
