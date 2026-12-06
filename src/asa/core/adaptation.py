"""Apply-time, label-free adaptation on the target batch (R92/R94).

All kinds here are *transductive*: they only use the unlabelled target batch
(never its true labels), so they are legitimate at application time. Every
non-``none`` kind needs a batch grouped by subject (single windows cannot
estimate statistics) and is therefore marked ``requires_batch`` in the asset.

Kinds
-----
``none``
    Identity.
``per_subject_center``
    Subtract each subject's own feature mean (Workload).
``per_subject_z``
    Standardise with each subject's own mean/std (SEED/ADFTD).
``ea``
    Euclidean Alignment (BCIC): whiten every subject block with the inverse
    square root of its own feature covariance.
``coral``
    CORAL: whiten the target block and recolour it with the covariance of the
    source (training) features frozen inside the asset (``adaptation.reference``).
``self_training``
    CORAL alignment followed by pseudo-label self-training: the frozen model
    labels the (aligned) target batch, high-confidence pseudo-labels re-fit a
    clone of the classifier, and the clone re-predicts. The asset model is
    never mutated.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .errors import AsaError
from .hashing import sha256_file

BATCH_KINDS = ("per_subject_center", "per_subject_z", "ea", "coral", "self_training")
REFERENCE_KINDS = ("coral", "self_training")
_DEFAULT_EPS = 1e-3
_LABEL_FREE_NOTE = (
    "adaptive on unlabelled target data (transductive); results depend on "
    "batch composition; true labels are never used"
)


# ---------------------------------------------------------------------------
# linear algebra helpers
# ---------------------------------------------------------------------------
def _sym(A: np.ndarray) -> np.ndarray:
    return (A + A.T) / 2.0


def _cov(F: np.ndarray) -> np.ndarray:
    F = np.asarray(F, dtype=np.float64)
    if F.ndim != 2:
        raise AsaError("F-272", f"features must be 2-D for adaptation, got shape {F.shape}")
    n = len(F)
    if n < 2:
        d = F.shape[1]
        return np.eye(d)
    Fc = F - F.mean(axis=0, keepdims=True)
    return _sym((Fc.T @ Fc) / (n - 1))


def _psd_sqrt(A: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(_sym(A))
    w = np.clip(w, 0.0, None)
    return (V * np.sqrt(w)) @ V.T


def _psd_inv_sqrt(A: np.ndarray, eps: float = _DEFAULT_EPS) -> np.ndarray:
    w, V = np.linalg.eigh(_sym(A))
    scale = float(np.trace(A)) / max(A.shape[0], 1)
    floor = max(float(eps) * max(scale, 1e-12), 1e-12)
    w = np.clip(w, floor, None)
    return (V * (1.0 / np.sqrt(w))) @ V.T


def adaptation_requires_batch(spec: dict | None) -> bool:
    spec = spec or {}
    if "requires_batch" in spec:
        return bool(spec["requires_batch"])
    return str(spec.get("kind", "none")) in BATCH_KINDS


# ---------------------------------------------------------------------------
# source reference (frozen inside the asset for coral/self-training)
# ---------------------------------------------------------------------------
def fit_adaptation_reference(F: np.ndarray, spec: dict | None = None) -> dict:
    """Estimate source-domain feature statistics from the training features."""
    F = np.asarray(F, dtype=np.float64)
    if F.ndim != 2:
        raise AsaError("F-001", "adaptation reference requires 2-D features",
                       {"reason": "INPUT_INVALID"})
    spec = spec or {}
    return {
        "kind": "feature_covariance",
        "cov": _cov(F),
        "mean": F.mean(axis=0),
        "n_features": int(F.shape[1]),
        "n_samples": int(F.shape[0]),
        "eps": float(spec.get("eps", _DEFAULT_EPS)),
        "source": "training features at build time",
    }


def save_adaptation_reference(ref: dict, out_dir: str | Path,
                              rel: str = "adaptation/reference.npz") -> dict:
    """Persist the source covariance inside the asset directory (atomic)."""
    out_dir = Path(out_dir)
    path = out_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        cov=np.asarray(ref["cov"], dtype=np.float64),
        mean=np.asarray(ref["mean"], dtype=np.float64),
        meta=np.array(json.dumps({
            "kind": ref.get("kind", "feature_covariance"),
            "n_features": int(ref["n_features"]),
            "n_samples": int(ref["n_samples"]),
            "eps": float(ref.get("eps", _DEFAULT_EPS)),
        })),
    )
    tmp.replace(path)
    return {
        "kind": ref.get("kind", "feature_covariance"),
        "file": rel,
        "sha256": sha256_file(path),
        "n_features": int(ref["n_features"]),
        "n_samples": int(ref["n_samples"]),
        "eps": float(ref.get("eps", _DEFAULT_EPS)),
    }


def load_adaptation_reference(ref: dict | None, base_dir: str | Path) -> dict:
    """Load and verify the source covariance referenced by ``asset.json``."""
    if not ref or not ref.get("file"):
        raise AsaError("F-273", "coral/self-training asset is missing adaptation.reference",
                       {"reason": "ASSET_INVALID"})
    path = Path(ref["file"])
    if not path.is_absolute():
        path = Path(base_dir) / path
    if not path.exists():
        raise AsaError("F-273", f"adaptation reference not found: {path}",
                       {"reason": "ASSET_INVALID"})
    expected = ref.get("sha256")
    if expected and sha256_file(path) != expected:
        raise AsaError("F-002", f"adaptation reference sha256 mismatch: {path}",
                       {"reason": "HASH_MISMATCH", "path": str(path)})
    data = np.load(path, allow_pickle=False)
    cov = np.asarray(data["cov"], dtype=np.float64)
    mean = np.asarray(data["mean"], dtype=np.float64)
    meta = json.loads(str(data["meta"])) if "meta" in data else {}
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or mean.shape != (cov.shape[0],):
        raise AsaError("F-273", f"invalid adaptation reference shape: cov={cov.shape}",
                       {"reason": "ASSET_INVALID"})
    return {"cov": cov, "mean": mean, "meta": meta, "n_features": int(cov.shape[0]),
            "eps": float(meta.get("eps", _DEFAULT_EPS)), "path": str(path)}


def prepare_asset_adaptation(spec: dict | None, F: np.ndarray,
                             out_dir: str | Path) -> tuple[dict, dict | None]:
    """Build the ``asset.adaptation`` block and freeze the reference if needed.

    Called by ``core.build`` while the training features are in memory; for
    ``coral``/``self_training`` this writes ``adaptation/reference.npz``.
    """
    spec = dict(spec or {"kind": "none"})
    kind = str(spec.get("kind", "none") or "none")
    if kind == "none":
        return {"kind": "none"}, None
    if kind not in BATCH_KINDS:
        raise AsaError("F-001", f"unsupported adaptation kind: {kind}",
                       {"reason": "INPUT_INVALID", "allowed": list(BATCH_KINDS)})
    block: dict = {
        "kind": kind,
        "scope": spec.get("scope", "subject"),
        "requires_batch": bool(spec.get("requires_batch", True)),
        "min_units": int(spec.get("min_units", 2)),
        "params": dict(spec.get("params") or {}),
    }
    for key in ("eps", "iterations", "confidence"):
        if key in spec and key not in block["params"]:
            block["params"][key] = spec[key]
    ref_info = None
    if kind in REFERENCE_KINDS:
        ref = fit_adaptation_reference(F, {**spec, **block["params"]})
        ref_info = save_adaptation_reference(ref, out_dir)
        block["reference"] = ref_info
    return block, ref_info


# ---------------------------------------------------------------------------
# target-batch transforms
# ---------------------------------------------------------------------------
def _group_info(subjects: np.ndarray, min_units: int) -> tuple[list, dict]:
    unique = list(np.unique(subjects))
    counts = {str(s): int((subjects == s).sum()) for s in unique}
    if not unique or min(counts.values()) < min_units:
        raise AsaError(
            "F-271",
            "adaptation requires batch input grouped by subject "
            f"(min_units={min_units}); got counts={counts}",
            {"reason": "BATCH_REQUIRED", "counts": counts, "min_units": min_units},
        )
    return unique, counts


def adapt_features(F: np.ndarray, subjects: np.ndarray, spec: dict | None,
                   reference: dict | None = None) -> tuple[np.ndarray, dict]:
    """Apply the label-free feature transform; returns ``(F_adapted, info)``."""
    spec = spec or {"kind": "none"}
    kind = str(spec.get("kind", "none") or "none")
    if kind == "none":
        return np.asarray(F), {"kind": "none", "applied": False,
                               "requires_batch": False, "label_free": False}

    F = np.asarray(F, dtype=np.float64)
    subjects = np.asarray(subjects)
    if subjects.shape[0] != F.shape[0]:
        raise AsaError("F-272", "subjects length does not match rows")
    min_units = int(spec.get("min_units", 2))
    unique, counts = _group_info(subjects, min_units)
    params = dict(spec.get("params") or {})
    eps = float(params.get("eps", spec.get("eps", _DEFAULT_EPS)))

    info: dict = {
        "kind": kind,
        "applied": True,
        "requires_batch": adaptation_requires_batch(spec),
        "label_free": True,
        "scope": spec.get("scope", "subject"),
        "min_units": min_units,
        "subjects": len(unique),
        "units_per_subject": counts,
        "note": _LABEL_FREE_NOTE,
    }
    out = F.copy()

    if kind in ("per_subject_center", "per_subject_z"):
        for s in unique:
            idx = subjects == s
            block = out[idx]
            if kind == "per_subject_center":
                out[idx] = block - block.mean(axis=0, keepdims=True)
            else:
                mean = block.mean(axis=0, keepdims=True)
                std = block.std(axis=0, keepdims=True)
                std[std == 0] = 1.0
                out[idx] = (block - mean) / std
        return out, info

    if kind == "ea":
        for s in unique:
            idx = subjects == s
            block = out[idx]
            W = _psd_inv_sqrt(_cov(block), eps)
            out[idx] = block @ W
        info["eps"] = eps
        return out, info

    if kind in REFERENCE_KINDS:
        if reference is None:
            raise AsaError("F-273", f"{kind} adaptation requires the asset reference covariance",
                           {"reason": "ASSET_INVALID"})
        dim = int(reference["n_features"])
        if F.shape[1] != dim:
            raise AsaError("F-272",
                           f"adaptation reference dim {dim} != feature dim {F.shape[1]}",
                           {"reason": "INPUT_INCOMPATIBLE"})
        Ct = np.asarray(reference["cov"], dtype=np.float64)
        mean_t = np.asarray(reference["mean"], dtype=np.float64)
        for s in unique:
            idx = subjects == s
            block = out[idx]
            Cs = _cov(block)
            M = _psd_inv_sqrt(Cs, eps) @ _psd_sqrt(Ct)
            out[idx] = (block - block.mean(axis=0, keepdims=True)) @ M + mean_t
        info["alignment"] = "coral"
        info["reference"] = {"n_features": dim, "eps": eps,
                             "sha256": spec.get("reference", {}).get("sha256")}
        return out, info

    raise AsaError("F-272", f"unsupported adaptation kind: {kind}")


def _align_proba(clf, F: np.ndarray, classes: list[str]) -> np.ndarray:
    p = clf.predict_proba(F)
    out = np.zeros((len(F), len(classes)), dtype=np.float64)
    for j, c in enumerate([str(v) for v in clf.classes_]):
        if c in classes:
            out[:, classes.index(c)] = p[:, j]
    return out


def _self_train(F: np.ndarray, model, classes: list[str], spec: dict) -> tuple[np.ndarray, dict]:
    from sklearn.base import clone

    params = dict(spec.get("params") or {})
    iterations = int(params.get("iterations", 2))
    confidence = float(params.get("confidence", 0.8))
    min_selected = max(2, len(classes))
    proba = _align_proba(model, F, classes)
    info: dict = {
        "iterations": 0,
        "confidence": confidence,
        "selected": 0,
        "note": "pseudo-labelled target batch only; asset model is not modified",
    }
    if len(classes) < 2:
        return proba, {**info, "skipped": "single class"}
    for it in range(max(0, iterations)):
        pred_idx = proba.argmax(axis=1)
        conf = proba.max(axis=1)
        mask = conf >= confidence
        if int(mask.sum()) < min_selected:
            info["skipped"] = "not enough high-confidence windows"
            break
        pseudo = np.asarray(classes)[pred_idx][mask]
        if len(set(pseudo.tolist())) < 2:
            info["skipped"] = "pseudo-labels cover a single class"
            break
        try:
            clf = clone(model)
            clf.fit(F[mask], pseudo)
            proba = _align_proba(clf, F, classes)
        except Exception as exc:  # noqa: BLE001
            info["skipped"] = f"classifier clone failed: {exc}"
            break
        info["iterations"] = it + 1
        info["selected"] = int(mask.sum())
        info["pseudo_distribution"] = {
            str(c): int((pseudo == c).sum()) for c in sorted(set(pseudo.tolist()))
        }
    return proba, info


def adapt_and_predict(F: np.ndarray, subjects: np.ndarray, spec: dict | None, model,
                      *, reference: dict | None = None) -> tuple[np.ndarray, list[str], dict]:
    """Transform the target batch, then predict ``(proba, classes, info)``."""
    F_adapted, info = adapt_features(F, subjects, spec, reference=reference)
    classes = [str(c) for c in model.classes_]
    proba = _align_proba(model, F_adapted, classes)
    if str((spec or {}).get("kind", "none")) == "self_training":
        proba, st_info = _self_train(F_adapted, model, classes, spec or {})
        info["self_training"] = st_info
    return proba, classes, info
