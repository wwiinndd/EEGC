from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score


def _ba(y_true, y_pred, classes) -> float:
    recalls = []
    for c in classes:
        mask = y_true == c
        if mask.any():
            recalls.append((y_pred[mask] == c).mean())
    return float(np.mean(recalls)) if recalls else float("nan")


def _auc(y_true, proba, classes) -> float | None:
    try:
        if len(classes) == 2:
            return float(roc_auc_score(y_true == classes[1], proba[:, 1]))
        return float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=classes))
    except Exception:  # noqa: BLE001
        return None


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
    classes: list[str],
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    unit: str = "recording",
) -> dict:
    """Aggregate metrics with R35 metadata (``schema``/``unit``).

    ``unit`` is the evaluation unit the labels/predictions refer to
    (recording/epoch/trial/segment/window); it is metadata only and never
    changes how the metrics themselves are computed.
    """
    classes = list(classes)
    ba = _ba(y_true, y_pred, classes)
    auc = _auc(y_true, proba, classes)
    recalls = {str(c): float((y_pred[y_true == c] == c).mean()) if (y_true == c).any() else None for c in classes}
    kappa = float(cohen_kappa_score(y_true, y_pred)) if len(classes) > 1 else None

    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    bas, aucs = [], []
    if len(uniq) >= 2:
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([np.where(groups == g)[0] for g in pick])
            if len(idx) == 0:
                continue
            bas.append(_ba(y_true[idx], y_pred[idx], classes))
            a = _auc(y_true[idx], proba[idx], classes)
            if a is not None:
                aucs.append(a)
    def ci(vals):
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) > 20 else None

    return {
        "schema": "asa.metrics/v1",
        "unit": str(unit or "recording"),
        "n": int(len(y_true)),
        "n_subjects": int(len(uniq)),
        "n_classes": len(classes),
        "chance": 1.0 / len(classes),
        "balanced_accuracy": ba,
        "balanced_accuracy_ci95": ci(bas),
        "cohen_kappa": kappa,
        "per_class_recall": recalls,
        "auc": auc,
        "auc_ci95": ci(aucs),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
        "majority_baseline": float(np.bincount([classes.index(c) for c in y_true]).max() / len(y_true)),
        "coverage": 1.0,
        "ci_method": "subject_bootstrap" if len(uniq) >= 2 else None,
        "n_groups_bootstrap": int(len(uniq)),
    }
