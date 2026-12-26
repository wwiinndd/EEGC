#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""common.py — shared I/O and the single unified metric computation.

Used by all nine dataset runners in this run directory.  Nothing here changes how a
model is fitted or split: it only turns an array of out-of-fold / one-shot predictions
into `predictions.jsonl`, `probabilities.npz` and `metrics.json`.

Metric conventions (task book §2):
  - balanced_accuracy : unweighted mean of per-class recall over `class_order`.
  - balanced_accuracy_ci95: group-clustered percentile bootstrap (2000 reps,
    seed 20261126).  Null when n_groups < 10 (clusters too few, e.g. BCIC 2 subjects).
  - cohen_kappa / macro_f1 / weighted_f1: sklearn defaults, pooled predictions.
  - per_class_recall/precision/f1 keyed by class name in `class_order` order.
  - confusion_matrix rows = truth, columns = prediction, order = `class_order`.
  - majority_prediction_fraction: share of the majority class in the true labels
    (task book §2 wording "按真值标签分布").
  - auc: probability-based; binary -> ROC AUC of the positive class,
    multiclass -> macro one-vs-rest ROC AUC.  `null` + not_available if no probs.
  - ece: top-label expected calibration error, 15 equal-width bins; null if no probs.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(__file__).resolve().parent


def save_dataset(ds: str, *, groups, y_true, y_pred, prob, class_order,
                 class_names, fold=None, meta=None, trial_id=None, scores=None):
    """Write <run>/<ds>/predictions.jsonl + probabilities.npz.

    rows: {group, y_true, y_pred, score} (+ fold / trial_id when available).
    score = P(predicted class) for multiclass, P(positive) for binary.
    """
    out = RUN / ds
    out.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    groups = np.asarray(groups).astype(str)
    n = len(y_true)
    if prob is not None:
        prob = np.asarray(prob, dtype=np.float64)
        assert prob.shape == (n, len(class_order)), (prob.shape, n, len(class_order))
    if scores is not None:
        scores = np.asarray(scores, dtype=np.float64)
        if scores.ndim == 1:
            assert scores.shape == (n,), (scores.shape, n)
        else:
            assert scores.shape == (n, len(class_order)), (scores.shape, n,
                                                            len(class_order))
    if fold is None:
        fold = np.ones(n, dtype=int)
    fold = np.asarray(fold).astype(int)
    if trial_id is None:
        trial_id = [f"{ds}#{i:06d}" for i in range(n)]
    lines = []
    for i in range(n):
        row = {
            "trial_id": str(trial_id[i]),
            "group": str(groups[i]),
            "y_true": int(y_true[i]),
            "y_pred": int(y_pred[i]),
            "fold": int(fold[i]),
        }
        if prob is not None:
            if len(class_order) == 2:
                row["score"] = float(prob[i, 1])
            else:
                row["score"] = float(prob[i, int(np.searchsorted(class_order, y_pred[i]))])
        lines.append(json.dumps(row, ensure_ascii=False))
    (out / "predictions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if prob is not None:
        np.savez_compressed(out / "probabilities.npz", prob=prob, y_true=y_true,
                            y_pred=y_pred, groups=groups,
                            classes=np.asarray(class_order))
    if scores is not None:
        np.savez_compressed(out / "decision_scores.npz", scores=scores, y_true=y_true,
                            y_pred=y_pred, groups=groups,
                            classes=np.asarray(class_order))
    payload = {
        "dataset": ds,
        "n": int(n),
        "class_order": list(map(int, class_order)),
        "class_names": list(class_names),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "probabilities_saved": prob is not None,
        "decision_scores_saved": scores is not None,
        "decision_scores_saved": scores is not None,
    }
    if meta:
        payload.update(meta)
    (out / "meta.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1)
                                   + "\n", encoding="utf-8")
    return out


def _bootstrap_ba(y, pred, groups, n_boot=2000, seed=20261126):
    """Group-clustered percentile bootstrap of balanced accuracy.

    Exact and fast: per group we precompute the class counts and the per-class correct
    counts, then a resample is just a weighted sum (same value as resampling rows).
    """
    uniq = np.unique(groups)
    if len(uniq) < 10:
        return None, "not_computed: n_groups<10"
    classes = np.unique(np.concatenate([y, pred]))
    n_cls = np.zeros((len(uniq), len(classes)), dtype=np.float64)
    diag = np.zeros((len(uniq), len(classes)), dtype=np.float64)
    for gi, g in enumerate(uniq):
        m = groups == g
        yg, pg = y[m], pred[m]
        for ci, c in enumerate(classes):
            n_cls[gi, ci] = np.sum(yg == c)
            diag[gi, ci] = np.sum((yg == c) & (pg == c))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        mult = np.bincount(pick, minlength=len(uniq)).astype(np.float64)
        nc = mult @ n_cls
        dc = mult @ diag
        present = nc > 0
        if present.sum() < 2:
            continue
        vals.append(float(np.mean(dc[present] / nc[present])))
    if not vals:
        return None, "not_computed: no valid bootstrap resample"
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], \
        f"group-clustered percentile bootstrap, 2000 reps, seed {seed}, " \
        f"{len(uniq)} clusters ({len(vals)} valid)"


def ece_top_label(prob, y_true, y_pred, n_bins=15):
    conf = prob.max(1)
    correct = (y_pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for k in range(n_bins):
        lo, hi = edges[k], edges[k + 1]
        m = (conf > lo) & (conf <= hi) if k else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        total += abs(correct[m].mean() - conf[m].mean()) * m.mean()
    return float(total)


def compute_metrics(ds, *, report_value, report_protocol, pipeline, class_order,
                    class_names, evaluation_unit, grouping_key, pred_path=None,
                    ba_mode="pooled", per_fold=None, notes=None, frozen=None,
                    scores_kind=None):
    """Read <ds>/predictions.jsonl (+ probabilities.npz) and write metrics.json.

    ba_mode: "pooled" (one BA over all OOF rows) or "fold_mean" (mean of per-fold BA,
    which is how the four 5-fold report values are defined).  `balanced_accuracy`
    always follows ba_mode; `balanced_accuracy_pooled` is stored alongside.
    """
    out = RUN / ds
    rows = [json.loads(l) for l in (out / "predictions.jsonl").read_text(
        encoding="utf-8").splitlines() if l]
    y = np.array([r["y_true"] for r in rows], dtype=int)
    p = np.array([r["y_pred"] for r in rows], dtype=int)
    groups = np.array([r["group"] for r in rows], dtype=str)
    folds = np.array([r["fold"] for r in rows], dtype=int)
    prob = None
    pp = out / "probabilities.npz"
    if pp.exists():
        d = np.load(pp, allow_pickle=True)
        prob = d["prob"]
    scores = None
    sp = out / "decision_scores.npz"
    if sp.exists():
        scores = np.load(sp, allow_pickle=True)["scores"]

    ba_pooled = float(balanced_accuracy_score(y, p))
    per_fold_ba = {}
    for f in np.unique(folds):
        m = folds == f
        if len(np.unique(y[m])) < 2:
            per_fold_ba[int(f)] = None
        else:
            per_fold_ba[int(f)] = float(balanced_accuracy_score(y[m], p[m]))
    valid = [v for v in per_fold_ba.values() if v is not None]
    ba_fold_mean = float(np.mean(valid)) if valid else None
    ba = ba_fold_mean if ba_mode == "fold_mean" else ba_pooled
    ci, ci_method = _bootstrap_ba(y, p, groups)

    prec = precision_score(y, p, labels=class_order, average=None, zero_division=0)
    rec = recall_score(y, p, labels=class_order, average=None, zero_division=0)
    f1 = f1_score(y, p, labels=class_order, average=None, zero_division=0)
    cm = confusion_matrix(y, p, labels=class_order)

    counts = np.array([np.sum(y == c) for c in class_order])
    majority = int(counts.argmax())
    maj_frac = float(counts[majority] / len(y))

    if prob is not None:
        if len(class_order) == 2:
            auc = float(roc_auc_score(y, prob[:, 1]))
            auc_kind = "roc_auc_binary_positive_class"
        else:
            auc = float(roc_auc_score(y, prob, multi_class="ovr", average="macro",
                                      labels=class_order))
            auc_kind = "roc_auc_ovr_macro"
        ece = ece_top_label(prob, y, p)
        ece_kind = "top_label_expected_calibration_error_15_bins"
    elif scores is not None:
        if len(class_order) == 2 and scores.ndim == 1:
            auc = float(roc_auc_score(y, scores))
        else:
            auc = float(np.mean([
                roc_auc_score((y == c).astype(int), scores[:, i])
                for i, c in enumerate(class_order)]))
        auc_kind = "roc_auc_ovr_macro_from_decision_function (rank-based; not a probability)"
        ece = None
        ece_kind = "not_available: only decision scores saved, not calibrated probabilities"
    else:
        auc = None
        auc_kind = "not_available: no probabilities / decision scores saved"
        ece = None
        ece_kind = "not_available: no probabilities saved"

    res = {
        "dataset": ds,
        "report_value": report_value,
        "report_protocol": report_protocol,
        "pipeline": pipeline,
        "n": int(len(y)),
        "n_groups": int(len(np.unique(groups))),
        "grouping_key": grouping_key,
        "evaluation_unit": evaluation_unit,
        "class_order": [int(c) for c in class_order],
        "class_names": list(class_names),
        "balanced_accuracy": ba,
        "balanced_accuracy_mode": ba_mode,
        "balanced_accuracy_pooled": ba_pooled,
        "balanced_accuracy_fold_mean": ba_fold_mean,
        "per_fold_ba": per_fold_ba,
        "balanced_accuracy_ci95": ci,
        "balanced_accuracy_ci95_method": ci_method,
        "cohen_kappa": float(cohen_kappa_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=class_order)),
        "weighted_f1": float(f1_score(y, p, average="weighted", labels=class_order)),
        "per_class_recall": {n_: float(v) for n_, v in zip(class_names, rec)},
        "per_class_precision": {n_: float(v) for n_, v in zip(class_names, prec)},
        "per_class_f1": {n_: float(v) for n_, v in zip(class_names, f1)},
        "confusion_matrix": cm.astype(int).tolist(),
        "majority_prediction_fraction": maj_frac,
        "majority_class": class_names[majority],
        "auc": auc,
        "auc_kind": auc_kind,
        "ece": ece,
        "ece_kind": ece_kind,
        "score_kind": scores_kind or (
            "probability_positive_class" if prob is not None and len(class_order) == 2
            else "probability_predicted_class" if prob is not None
            else "decision_function" if scores is not None else "not_available"),
        "probabilities_saved": prob is not None,
        "decision_scores_saved": scores is not None,
        "ba_delta_vs_report": None if ba is None or report_value is None else ba - report_value,
        "ba_within_0.001": (None if ba is None or report_value is None
                            else bool(abs(ba - report_value) <= 0.001)),
        "notes": notes,
    }
    if frozen is not None:
        res["frozen"] = frozen
    (out / "metrics.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return res
