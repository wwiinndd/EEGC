"""Asset contract validation: what makes a *full* asset complete (2026-12-03).

Two classes exist:

* ``preprocessing`` — a preprocessing-only asset: no model, executable by the
  "仅预处理" path and exportable, never used to predict;
* ``full`` — either **raw-capable** (``compat.input="raw_eeg"``: preprocessing
  spec + a built-in feature extractor + fitted model) or **feature-array**
  (``compat.input="feature_array"``, ``method.features="precomputed"``: the
  caller supplies ``X (n_units, 1, feature_dim)``).

``validate_asset_contract`` is used by ``asa asset-check`` so assets completed
by hand/research exports can be checked before import.
"""
from __future__ import annotations

import json
from pathlib import Path

from .hashing import sha256_canonical, sha256_file
from ..tools.features import FEATURES

ASSET_SCHEMA = "asa.asset/v1"
INPUT_RAW = "raw_eeg"
INPUT_FEATURES = "feature_array"
INPUT_PREPROCESSED = "preprocessed"
INPUTS = (INPUT_RAW, INPUT_FEATURES, INPUT_PREPROCESSED)


def _body_sha(raw: dict) -> str:
    return sha256_canonical({k: v for k, v in raw.items() if k != "hashes"})


def _issue(level: str, field: str, message: str) -> dict:
    return {"level": level, "field": field, "message": message}


def infer_input(raw: dict) -> str:
    compat = raw.get("compat") or {}
    explicit = str(compat.get("input") or "").strip()
    if explicit in INPUTS:
        return explicit
    if (raw.get("method") or {}).get("features") == "precomputed":
        return INPUT_FEATURES
    return INPUT_RAW


def validate_asset_contract(path: str | Path, *, require_model_hash: bool = True) -> dict:
    """Return ``{ok, asset_class, input, errors, warnings, asset}``."""
    target = Path(path)
    if target.is_dir():
        target = target / "asset.json"
    errors: list[dict] = []
    warnings: list[dict] = []
    if not target.exists():
        return {"ok": False, "asset_class": None, "input": None,
                "errors": [_issue("error", "asset.json", f"not found: {target}")],
                "warnings": [], "asset": None}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "asset_class": None, "input": None,
                "errors": [_issue("error", "asset.json", f"invalid JSON: {exc}")],
                "warnings": [], "asset": None}
    if not isinstance(raw, dict):
        return {"ok": False, "asset_class": None, "input": None,
                "errors": [_issue("error", "asset.json", "must be an object")],
                "warnings": [], "asset": None}
    root = target.parent

    if raw.get("schema_version") != ASSET_SCHEMA:
        errors.append(_issue("error", "schema_version",
                             f"expected {ASSET_SCHEMA}, got {raw.get('schema_version')!r}"))
    asset_class = raw.get("asset_class", "full")
    if asset_class not in ("full", "preprocessing"):
        errors.append(_issue("error", "asset_class",
                             f"unsupported asset_class: {asset_class!r}"))
    for field in ("asset_id", "name", "version"):
        if not str(raw.get(field) or "").strip():
            errors.append(_issue("error", field, "required non-empty string"))
    task = raw.get("task")
    if not isinstance(task, dict):
        errors.append(_issue("error", "task", "object required (labels/unit)"))
    elif not str(task.get("unit") or "").strip() and asset_class == "full":
        errors.append(_issue("error", "task.unit", "unit required for full assets"))

    input_kind = infer_input(raw)
    compat = raw.get("compat") or {}
    if "input" not in compat:
        warnings.append(_issue("warning", "compat.input",
                               f"missing; inferred {input_kind!r}"))
    if "raw_eeg" not in compat:
        warnings.append(_issue("warning", "compat.raw_eeg",
                               f"missing; inferred {input_kind == INPUT_RAW}"))
    elif bool(compat.get("raw_eeg")) != (input_kind == INPUT_RAW):
        errors.append(_issue("error", "compat.raw_eeg",
                             f"disagrees with compat.input={input_kind!r}"))

    method = raw.get("method") or {}
    features = str(method.get("features") or "").strip()
    feature_dim = method.get("feature_dim")
    feature_scope = str(method.get("feature_scope") or "unit")
    if feature_scope not in ("unit", "batch"):
        errors.append(_issue("error", "method.feature_scope",
                             f"must be unit|batch, got {feature_scope!r}"))
    if asset_class == "full":
        if not features:
            errors.append(_issue("error", "method.features", "required for full assets"))
        elif input_kind == INPUT_FEATURES and features != "precomputed":
            errors.append(_issue("error", "method.features",
                                 "feature_array input requires features='precomputed'"))
        elif input_kind == INPUT_RAW and features == "precomputed":
            errors.append(_issue("error", "compat.input",
                                 "raw_eeg input cannot use features='precomputed'"))
        if not isinstance(feature_dim, int) or feature_dim <= 0:
            errors.append(_issue("error", "method.feature_dim",
                                 "positive integer required for full assets"))
        if features and features not in FEATURES:
            entry = next((t for t in method.get("tools") or []
                          if t.get("kind") == "feature" and str(t.get("id")) == features), None)
            if entry is None:
                errors.append(_issue("error", "method.tools",
                                     f"custom feature {features!r} is not declared in method.tools"))
            else:
                module_rel = str(entry.get("module") or "")
                tool_path = root / module_rel
                if not module_rel or not tool_path.is_file():
                    errors.append(_issue("error", "method.tools",
                                         f"feature module not found: {module_rel!r}"))
                else:
                    expected = str(entry.get("sha256") or "")
                    if not expected:
                        errors.append(_issue("error", "method.tools",
                                             f"feature tool {features!r} has no sha256"))
                    elif sha256_file(tool_path) != expected:
                        errors.append(_issue("error", "method.tools",
                                             f"feature module sha256 mismatch for {features!r}"))

        fitted = raw.get("fitted") or {}
        model_file = str(fitted.get("model_file") or "model.joblib")
        model_path = root / model_file
        if not model_path.exists():
            errors.append(_issue("error", "fitted.model_file",
                                 f"model file not found: {model_file}"))
        elif require_model_hash:
            expected = str(fitted.get("model_sha256") or "")
            actual = sha256_file(model_path)
            if not expected:
                errors.append(_issue("error", "fitted.model_sha256",
                                     "required for full assets"))
            elif expected != actual:
                errors.append(_issue("error", "fitted.model_sha256",
                                     "does not match model file"))
        n_features = fitted.get("n_features")
        if isinstance(n_features, int) and isinstance(feature_dim, int) \
                and n_features != feature_dim:
            errors.append(_issue("error", "fitted.n_features",
                                 f"n_features {n_features} != feature_dim {feature_dim}"))
    else:
        if raw.get("fitted") not in (None, {}):
            warnings.append(_issue("warning", "fitted",
                                   "preprocessing assets should have fitted=null"))
        if features and features != "precomputed":
            warnings.append(_issue("warning", "method.features",
                                   "preprocessing assets normally have empty features"))

    spec = (raw.get("preprocessing") or {}).get("spec")
    if input_kind == INPUT_RAW and asset_class == "full":
        if not isinstance(spec, dict) or not spec:
            errors.append(_issue("error", "preprocessing.spec",
                                 "raw_eeg assets must record the preprocessing spec"))
        elif not isinstance(spec.get("unit_mapping"), dict):
            warnings.append(_issue("warning", "preprocessing.spec.unit_mapping",
                                   "missing unit mapping; readers use defaults"))
        derive = spec.get("derive")
        if derive is not None:
            if not isinstance(derive, list) or any(
                    not isinstance(pair, (list, tuple)) or len(pair) != 2 for pair in derive):
                errors.append(_issue("error", "preprocessing.spec.derive",
                                     "derive must be a list of [A, B] pairs"))
            elif not isinstance(spec.get("channels"), list) or not spec.get("channels"):
                errors.append(_issue("error", "preprocessing.spec.channels",
                                     "derive requires the source channel list"))
            else:
                sources = {str(c).upper() for c in spec["channels"]}
                missing = [c for pair in derive for c in pair
                           if str(c).upper() not in sources]
                if missing:
                    errors.append(_issue("error", "preprocessing.spec.derive",
                                         f"derive sources not in channels: {missing[:6]}"))
                compat_channels = compat.get("channels") or []
                if isinstance(compat_channels, list) and compat_channels                         and len(compat_channels) != len(derive):
                    errors.append(_issue("error", "compat.channels",
                                         f"compat.channels {len(compat_channels)} != derive {len(derive)}"))
    channels = compat.get("channels")
    if input_kind == INPUT_RAW and asset_class == "full":
        if not isinstance(channels, list) or not channels:
            warnings.append(_issue("warning", "compat.channels",
                                   "empty; apply will fall back to feature-dim checks"))
    if input_kind == INPUT_FEATURES:
        compat_dim = compat.get("feature_dim")
        if isinstance(compat_dim, int) and isinstance(feature_dim, int) \
                and compat_dim != feature_dim:
            errors.append(_issue("error", "compat.feature_dim",
                                 f"compat.feature_dim {compat_dim} != method.feature_dim {feature_dim}"))

    hashes = raw.get("hashes") or {}
    stored = hashes.get("asset_sha256")
    if stored:
        actual = _body_sha(raw)
        if stored != actual:
            errors.append(_issue("error", "hashes.asset_sha256",
                                 "asset.json content hash mismatch"))
    else:
        warnings.append(_issue("warning", "hashes.asset_sha256",
                               "missing; import will not be able to verify the body"))

    return {
        "ok": not errors,
        "asset_class": asset_class,
        "input": input_kind,
        "features": features or None,
        "feature_dim": feature_dim if isinstance(feature_dim, int) else None,
        "errors": errors,
        "warnings": warnings,
        "asset": {
            "asset_id": raw.get("asset_id"),
            "name": raw.get("name"),
            "version": raw.get("version"),
            "path": str(target),
        },
    }
