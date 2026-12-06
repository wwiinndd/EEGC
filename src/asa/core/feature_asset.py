"""Build ``asa.asset/v1`` assets from precomputed feature caches (R87/R91/R93).

The nine-task methods are mostly
feature-space methods: the expensive, dataset-specific part is feature
extraction, while the reported classifier is a small ML model on those
features.  This module turns an existing feature cache (``npz`` with one row
per evaluation unit) into a *full* asset that the normal apply path can use:

- the asset declares ``method.features = "precomputed"`` and
  ``compat.input = "feature_array"`` (``raw_eeg=false``): it accepts feature
  arrays ``X`` of shape ``(n, 1, dim)`` (or ``(n, dim)``), not raw EEG;
- training is ``StandardScaler`` + the requested built-in classifier (SVC,
  LDA, HGB, ...);
- validation metrics are out-of-fold (LOSO / grouped k-fold / holdout) and are
  recomputed from the cache, never copied from the paper.  The paper-reported
  balanced accuracy is stored separately under ``validation.paper_reported``;
- the final model is fit on all rows (cold-build semantics), exactly like
  ``core.build``; the OOF metrics are the honest generalisation estimate.

The builder is idempotent: an existing output directory is never overwritten
(``F-001``) unless the caller asks for the next ``-vN`` suffix.
"""
from __future__ import annotations

import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import __version__
from ..tools.classifiers import CLASSIFIERS, make_classifier
from ..tools.registry import tool_ref
from .errors import AsaError
from .hashing import sha256_canonical, sha256_file, write_json_atomic
from .metrics import compute_metrics
from .naming import asset_version, version_suffix, version_suffix_path

PROTOCOLS = ("loso", "kfold", "holdout")
EVAL_SPLIT_VALUES = {"test", "val", "eval", "holdout", "1", "true"}
TRAIN_SPLIT_VALUES = {"train", "0", "false"}
FEATURE_CACHE_SCHEMA = "asa.feature_cache/v1"
PREPROCESSING_SCHEMA = "asa.preprocessing/v1"


@dataclass
class FeatureAssetSpec:
    """Task metadata + training configuration for a feature-cache asset."""

    name: str
    labels: dict = field(default_factory=dict)
    unit: str = "segment"
    classifier: str = "svm_rbf"
    classifier_params: dict = field(default_factory=dict)
    protocol: str = "loso"
    k: int = 5
    seed: int = 0
    val_ratio: float = 0.2
    n_boot: int = 2000
    paper_ba: float | None = None
    paper_source: str | None = None
    dataset: str | None = None
    protocol_note: str | None = None
    preprocessing_source: str | None = None
    source_runs: list[str] = field(default_factory=list)
    source_keys: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def validate(self) -> None:
        if not str(self.name or "").strip():
            raise AsaError("F-001", "asset name is required", {"reason": "INPUT_INVALID"})
        if self.classifier not in CLASSIFIERS:
            raise AsaError("F-001", f"unsupported classifier: {self.classifier!r}",
                           {"reason": "INPUT_INVALID", "allowed": list(CLASSIFIERS)})
        if self.protocol not in PROTOCOLS:
            raise AsaError("F-001", f"unsupported protocol: {self.protocol!r}",
                           {"reason": "INPUT_INVALID", "allowed": list(PROTOCOLS)})
        if self.paper_ba is not None:
            lo, hi = float(self.paper_ba), float(self.paper_ba)
            if not (0.0 <= lo <= 1.0 and 0.0 <= hi <= 1.0):
                raise AsaError("F-001", "paper_ba must be in [0, 1]",
                               {"reason": "INPUT_INVALID"})
        if not (0.0 < float(self.val_ratio) < 1.0):
            raise AsaError("F-001", "val_ratio must be in (0, 1)",
                           {"reason": "INPUT_INVALID"})


def _string_array(values: np.ndarray) -> np.ndarray:
    return np.asarray([str(v) for v in values], dtype=object)


def load_feature_cache(
    path: str | Path,
    *,
    x_key: str = "X",
    y_key: str = "y",
    group_key: str = "groups",
    fold_key: str = "folds",
    split_key: str = "split",
) -> dict:
    """Load and validate an ``npz`` feature cache.

    X may be ``(n, dim)`` or ``(n, 1, dim)``; the middle singleton axis is the
    apply-time shape and is removed here.  ``y`` and ``groups`` (when present)
    must have one entry per row; optional ``folds`` (int per row) or ``split``
    (``train``/``test``) arrays override the protocol's own fold generation.
    """
    path = Path(path)
    if not path.exists():
        raise AsaError("F-070", f"feature cache not found: {path}",
                       {"reason": "FEATURE_CACHE_INVALID"})
    try:
        data = np.load(path, allow_pickle=False)
        keys = set(data.files)
    except Exception as exc:  # noqa: BLE001
        raise AsaError("F-070", f"cannot read feature cache: {exc}",
                       {"reason": "FEATURE_CACHE_INVALID"}) from exc
    missing = [k for k in (x_key, y_key) if k not in keys]
    if missing:
        raise AsaError("F-070", f"feature cache missing keys: {missing}",
                       {"reason": "FEATURE_CACHE_INVALID", "available": sorted(keys)})
    X = np.asarray(data[x_key])
    if X.ndim == 3 and X.shape[1] == 1:
        X = X[:, 0, :]
    if X.ndim != 2:
        raise AsaError("F-070", f"feature cache X must be (n, dim) or (n, 1, dim); got {X.shape}",
                       {"reason": "FEATURE_CACHE_INVALID"})
    if not np.issubdtype(X.dtype, np.number):
        raise AsaError("F-070", "feature cache X must be numeric",
                       {"reason": "FEATURE_CACHE_INVALID"})
    X = np.asarray(X, dtype=np.float64)
    if len(X) < 2 or X.shape[1] < 1:
        raise AsaError("F-070", f"feature cache is too small: X{X.shape}",
                       {"reason": "FEATURE_CACHE_INVALID"})
    if not np.all(np.isfinite(X)):
        raise AsaError("F-070", "feature cache X contains NaN/Inf",
                       {"reason": "FEATURE_CACHE_INVALID"})
    y_raw = np.asarray(data[y_key]).reshape(-1)
    if len(y_raw) != len(X):
        raise AsaError("F-070", f"X/y length mismatch: {len(X)} vs {len(y_raw)}",
                       {"reason": "FEATURE_CACHE_INVALID"})
    y = _string_array(y_raw)
    classes = sorted(set(y.tolist()))
    if len(classes) < 2:
        raise AsaError("F-031", f"feature cache has fewer than two classes: {classes}",
                       {"reason": "SPLIT_CLASS_MISSING"})
    groups = (_string_array(np.asarray(data[group_key]).reshape(-1))
              if group_key in keys else np.asarray([f"row{i}" for i in range(len(X))], dtype=object))
    if len(groups) != len(X):
        raise AsaError("F-070", f"X/groups length mismatch: {len(X)} vs {len(groups)}",
                       {"reason": "FEATURE_CACHE_INVALID"})
    folds = None
    if fold_key in keys:
        folds = np.asarray(data[fold_key]).reshape(-1)
        if len(folds) != len(X):
            raise AsaError("F-070", "X/folds length mismatch",
                           {"reason": "FEATURE_CACHE_INVALID"})
    split = None
    if split_key in keys:
        split = _string_array(np.asarray(data[split_key]).reshape(-1)).tolist()
        unknown = set(v.lower() for v in split) - EVAL_SPLIT_VALUES - TRAIN_SPLIT_VALUES
        if unknown:
            raise AsaError("F-070", f"unknown split values: {sorted(unknown)}",
                           {"reason": "FEATURE_CACHE_INVALID"})
        if len(split) != len(X):
            raise AsaError("F-070", "X/split length mismatch",
                           {"reason": "FEATURE_CACHE_INVALID"})
    return {
        "X": X,
        "y": y,
        "y_raw": y_raw,
        "groups": groups,
        "folds": folds,
        "split": split,
        "keys": {"x": x_key, "y": y_key, "groups": group_key if group_key in keys else None,
                 "folds": fold_key if fold_key in keys else None,
                 "split": split_key if split_key in keys else None},
        "path": path,
        "sha256": sha256_file(path),
    }


def _group_count(groups: np.ndarray) -> int:
    return len(set(groups.tolist()))


def _fold_plan(cache: dict, spec: FeatureAssetSpec) -> tuple[list[tuple[object, np.ndarray]], str]:
    """Return ``[(fold_id, test_indices), ...]`` and the evaluation kind."""
    n = len(cache["X"])
    y, groups = cache["y"], cache["groups"]
    if cache["folds"] is not None:
        folds = cache["folds"]
        out = [(str(f), np.where(folds == f)[0]) for f in sorted(set(folds.tolist()))]
        if len(out) < 2:
            raise AsaError("F-030", "explicit folds array must contain at least two folds",
                           {"reason": "SPLIT_INFEASIBLE"})
        return out, "kfold"
    if spec.protocol == "holdout":
        if cache["split"] is not None:
            labels = [v.lower() for v in cache["split"]]
            test = np.asarray([v in EVAL_SPLIT_VALUES for v in labels])
            if not test.any() or test.all():
                raise AsaError("F-030", "split array must contain both train and test rows",
                               {"reason": "SPLIT_INFEASIBLE"})
            return [("holdout", np.where(test)[0])], "holdout"
        n_groups = _group_count(groups)
        if n_groups >= 2:
            splitter = GroupShuffleSplit(n_splits=1, test_size=spec.val_ratio,
                                         random_state=spec.seed)
            _, test = next(splitter.split(cache["X"], y, groups=groups))
        else:
            counts = [int((y == c).sum()) for c in sorted(set(y.tolist()))]
            test_size = max(1, int(round(spec.val_ratio * n)))
            if min(counts) < 2 or test_size >= n:
                raise AsaError("F-030", "holdout split is infeasible for this cache",
                               {"reason": "SPLIT_INFEASIBLE"})
            splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size,
                                              random_state=spec.seed)
            _, test = next(splitter.split(np.zeros(n), y))
        return [("holdout", np.asarray(test))], "holdout"
    if spec.protocol == "loso":
        uniq = sorted(set(groups.tolist()))
        if len(uniq) < 2:
            raise AsaError("F-030", "LOSO needs at least two groups",
                           {"reason": "SPLIT_INFEASIBLE"})
        return [(g, np.where(groups == g)[0]) for g in uniq], "loso"
    # kfold: grouped when possible, otherwise stratified
    n_groups = _group_count(groups)
    if n_groups >= 2:
        n_splits = min(int(spec.k), n_groups)
        splitter = GroupKFold(n_splits=n_splits)
        folds = list(splitter.split(cache["X"], y, groups=groups))
    else:
        counts = [int((y == c).sum()) for c in sorted(set(y.tolist()))]
        n_splits = min(int(spec.k), min(counts))
        if n_splits < 2:
            raise AsaError("F-030", "k-fold split is infeasible for this cache",
                           {"reason": "SPLIT_INFEASIBLE"})
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                   random_state=spec.seed)
        folds = list(splitter.split(cache["X"], y))
    return [(str(i), np.asarray(va)) for i, (_, va) in enumerate(folds)], "kfold"


def _classifier(spec: FeatureAssetSpec):
    params = dict(spec.classifier_params or {})
    params.pop("probability", None)  # SVC(probability=True) is set by the factory
    return make_classifier(spec.classifier, params)


def _pipeline(spec: FeatureAssetSpec):
    return make_pipeline(StandardScaler(), _classifier(spec))


def _align_proba(proba: np.ndarray, model_classes, classes: list[str]) -> np.ndarray:
    out = np.zeros((len(proba), len(classes)), dtype=np.float64)
    index = {c: i for i, c in enumerate(classes)}
    for j, c in enumerate([str(v) for v in model_classes]):
        if c in index:
            out[:, index[c]] = proba[:, j]
    return out


def _oof(cache: dict, spec: FeatureAssetSpec) -> dict:
    """Fit one pipeline per fold and return pooled out-of-fold predictions."""
    X, y = cache["X"], cache["y"]
    classes = sorted(set(y.tolist()))
    folds, evaluation_kind = _fold_plan(cache, spec)
    oof_pred = np.empty(len(X), dtype=object)
    oof_proba = np.zeros((len(X), len(classes)), dtype=np.float64)
    covered = np.zeros(len(X), dtype=bool)
    fold_scores = []
    for fold_id, test_idx in folds:
        train_mask = np.ones(len(X), dtype=bool)
        train_mask[test_idx] = False
        train_idx = np.where(train_mask)[0]
        if len(train_idx) == 0 or len(test_idx) == 0:
            raise AsaError("F-030", f"empty fold {fold_id!r}", {"reason": "SPLIT_EMPTY_FOLD"})
        missing = [c for c in classes if not (y[train_idx] == c).any()]
        if missing:
            raise AsaError("F-031", f"fold {fold_id!r} training split misses classes {missing}",
                           {"reason": "SPLIT_CLASS_MISSING"})
        pipe = _pipeline(spec)
        pipe.fit(X[train_idx], y[train_idx])
        proba = _align_proba(pipe.predict_proba(X[test_idx]), pipe.classes_, classes)
        pred = np.asarray(classes, dtype=object)[proba.argmax(axis=1)]
        oof_proba[test_idx] = proba
        oof_pred[test_idx] = pred
        covered[test_idx] = True
        from sklearn.metrics import balanced_accuracy_score

        fold_scores.append({
            "fold": str(fold_id),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "balanced_accuracy": float(balanced_accuracy_score(y[test_idx], pred)),
        })
    return {
        "pred": oof_pred[covered],
        "proba": oof_proba[covered],
        "y_true": y[covered],
        "groups": cache["groups"][covered],
        "classes": classes,
        "evaluation_kind": evaluation_kind,
        "n_folds": len(folds),
        "fold_scores": fold_scores,
        "oof_mask": covered,
    }


def _jsonable(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _weights_summary(pipe, n_features: int, model_sha: str) -> dict:
    """``fitted.weights_summary`` for the fitted scaler+classifier pipeline."""
    clf = pipe.named_steps["classifier"]
    classes = [str(c) for c in getattr(clf, "classes_", [])]
    from .build import weights_summary

    summary = weights_summary(clf, n_features, model_sha)
    summary["pipeline"] = ["standard_scaler", type(clf).__name__]
    summary["scaler"] = {"with_mean": True, "with_std": True,
                         "n_features_in": int(getattr(pipe.named_steps["standardscaler"],
                                                      "n_features_in_", n_features))}
    return summary


def _provenance(cache: dict, spec: FeatureAssetSpec, *, version: str,
                 out_dir: Path, extra: dict | None = None) -> dict:
    class_counts = {c: int((cache["y"] == c).sum())
                    for c in sorted(set(cache["y"].tolist()))}
    prov = {
        "source_runs": [str(p) for p in spec.source_runs],
        "source_feature_file": str(cache["path"]),
        "source_feature_sha256": cache["sha256"],
        "source_keys": dict(cache["keys"]),
        "feature_cache": {
            "schema": FEATURE_CACHE_SCHEMA,
            "n_rows": int(len(cache["X"])),
            "feature_dim": int(cache["X"].shape[1]),
            "n_groups": int(_group_count(cache["groups"])),
            "classes": sorted(set(cache["y"].tolist())),
            "class_counts": class_counts,
        },
        "dataset": spec.dataset,
        "protocol_note": spec.protocol_note,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "code_version": __version__,
        "asset_version": version,
        "version_suffix": version_suffix(out_dir),
        "python_version": platform.python_version(),
        "platform": sys.platform,
        "build_config": {
            "name": spec.name,
            "classifier": spec.classifier,
            "classifier_params": _jsonable(spec.classifier_params),
            "scaler": "standard",
            "protocol": spec.protocol,
            "k": spec.k,
            "seed": spec.seed,
            "val_ratio": spec.val_ratio,
            "unit": spec.unit,
            "labels": {str(k): str(v) for k, v in (spec.labels or {}).items()},
            "paper_ba": spec.paper_ba,
            "paper_source": spec.paper_source,
        },
    }
    for key, value in (spec.provenance or {}).items():
        if value is not None:
            prov[key] = _jsonable(value)
    if extra:
        prov.update(_jsonable(extra))
    return prov


def _write_asset(out_dir: Path, asset: dict) -> Path:
    body = {k: v for k, v in asset.items() if k != "hashes"}
    asset.setdefault("hashes", {})["asset_sha256"] = sha256_canonical(body)
    return write_json_atomic(out_dir / "asset.json", asset)


def build_feature_asset(
    npz_path: str | Path,
    out_dir: str | Path,
    spec: FeatureAssetSpec,
    *,
    x_key: str = "X",
    y_key: str = "y",
    group_key: str = "groups",
    fold_key: str = "folds",
    split_key: str = "split",
    on_exists: str = "fail",
) -> dict:
    """Build a full ``asa.asset/v1`` asset from a precomputed feature cache.

    ``on_exists="fail"`` (default) raises ``F-001`` when the output directory is
    not empty; ``on_exists="suffix"`` picks ``<dir>-v2``/``-v3`` instead.  The
    cache itself is never modified.
    """
    spec.validate()
    if on_exists not in ("fail", "suffix"):
        raise AsaError("F-001", f"unsupported on_exists policy: {on_exists}",
                       {"reason": "INPUT_INVALID"})
    cache = load_feature_cache(npz_path, x_key=x_key, y_key=y_key,
                               group_key=group_key, fold_key=fold_key,
                               split_key=split_key)
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if on_exists == "fail":
            raise AsaError("F-001", f"output directory already exists and is not empty: {out_dir}",
                           {"reason": "ASSET_EXISTS", "path": str(out_dir)})
        out_dir = version_suffix_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    oof = _oof(cache, spec)
    metrics = compute_metrics(
        oof["y_true"], oof["pred"], oof["proba"], oof["classes"], oof["groups"],
        n_boot=int(spec.n_boot), seed=spec.seed, unit=spec.unit,
    )
    metrics["evaluation_kind"] = oof["evaluation_kind"]
    metrics["n_folds"] = oof["n_folds"]
    metrics["oof_rows"] = int(oof["oof_mask"].sum())
    metrics["oof_coverage"] = float(oof["oof_mask"].mean())
    if spec.protocol == "holdout":
        metrics["note"] = "out-of-fold metrics on the held-out split only"

    pipe = _pipeline(spec)
    pipe.fit(cache["X"], cache["y"])
    model_file = "model.joblib"
    model_path = out_dir / model_file
    joblib.dump(pipe, model_path)
    model_sha = sha256_file(model_path)
    n_features = int(cache["X"].shape[1])
    classes = sorted(set(cache["y"].tolist()))
    display = {str(c): str((spec.labels or {}).get(str(c), c)) for c in classes}
    version = asset_version(out_dir)
    tools = [
        tool_ref("feature", "precomputed", params={}),
        tool_ref("classifier", spec.classifier, params=spec.classifier_params),
        tool_ref("metric", "balanced_accuracy"),
    ]
    validation = {
        "protocol": spec.protocol,
        "evaluation_kind": oof["evaluation_kind"],
        "metrics": metrics,
        "fold_scores": _jsonable(oof["fold_scores"]),
        "paper_reported": (
            {"ba": float(spec.paper_ba), "source": spec.paper_source}
            if spec.paper_ba is not None else None
        ),
    }
    asset = {
        "schema_version": "asa.asset/v1",
        "asset_id": spec.name,
        "name": spec.name,
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "asset_class": "full",
        "task": {
            "labels": display,
            "unit": spec.unit,
            "source_format": "array_npz",
            "source_kind": "feature_cache",
        },
        "preprocessing": {
            "schema": PREPROCESSING_SCHEMA,
            "spec": {"bandpass": None, "notch": None, "resample_hz": None,
                     "window_s": None, "step_s": None,
                     "unit_mapping": {"unit": "trial", "array": "passthrough",
                                      "label_column": None}},
            "source": spec.preprocessing_source or (
                "precomputed feature cache; no signal preprocessing is re-applied"),
            "tools": [],
        },
        "method": {
            "features": "precomputed",
            "feature_params": {},
            "feature_dim": n_features,
            "classifier": spec.classifier,
            "classifier_params": _jsonable(spec.classifier_params),
            "tools": tools,
            "decode_plan": {
                "plan_id": f"precomputed-{spec.classifier}",
                "scaler": "standard",
                "classifier": spec.classifier,
                "validation_protocol": spec.protocol,
                "evaluation_kind": oof["evaluation_kind"],
                "n_folds": oof["n_folds"],
                "oof_ba": float(metrics["balanced_accuracy"]),
            },
        },
        "fitted": {
            "model_file": model_file,
            "model_sha256": model_sha,
            "weights_sha256": model_sha,
            "n_features": n_features,
            "weights_summary": _weights_summary(pipe, n_features, model_sha),
        },
        "compat": {
            "input": "feature_array",
            "raw_eeg": False,
            "sampling_rate_hz": None,
            "window_s": None,
            "step_s": None,
            "feature_dim": n_features,
            "notes": ("accepts precomputed feature arrays with shape (n, 1, dim) "
                      f"(dim={n_features}); raw EEG is not supported because the "
                      "asset starts in feature space"),
        },
        "adaptation": {"kind": "none"},
        "validation": validation,
        "provenance": _provenance(cache, spec, version=version, out_dir=out_dir),
    }
    _write_asset(out_dir, asset)
    return {
        "asset_path": str(out_dir / "asset.json"),
        "asset_id": spec.name,
        "version": version,
        "protocol": spec.protocol,
        "evaluation_kind": oof["evaluation_kind"],
        "n": int(len(cache["X"])),
        "n_subjects": int(_group_count(cache["groups"])),
        "n_features": n_features,
        "oof_ba": float(metrics["balanced_accuracy"]),
        "paper_reported_ba": spec.paper_ba,
        "model_sha256": model_sha,
        "metrics": metrics,
    }
