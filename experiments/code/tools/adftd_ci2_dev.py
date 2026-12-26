#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_ci2_dev.py — 为两个固定集成补被试级 bootstrap CI 与逐类 recall（dev-only）。

`adftd_ens_dev.py` / `adftd_ens2_dev.py` 只输出了点估计与配对 Δ；本脚本用同一成员/同一 LOSO
重算 OOF 预测，输出 BA 的被试重抽 95% CI、Kappa、逐类 recall，供 `metrics/final_numbers.yaml` 登记。
**test 不参与**。用法：`.venv/bin/python tools/adftd_ci2_dev.py --raw <feats.npz> --deriv <deriv_feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES  # noqa: E402


def lr(C=1.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=C))


def members_cross():
    return {
        "logreg_raw": lambda X: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=500, tol=1e-3,
                                                 class_weight="balanced", C=1.0)),
        "logreg_deriv": lambda X: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=500, tol=1e-3,
                                                 class_weight="balanced", C=1.0)),
        "kbest30_raw": lambda X: make_pipeline(
            StandardScaler(), SelectKBest(f_classif, k=30),
            LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0)),
        "pca40_raw": lambda X: make_pipeline(
            StandardScaler(), PCA(n_components=40, random_state=0),
            LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0)),
    }


def members_raw():
    return {
        "logreg": lambda X: lr(1.0),
        "kbest30": lambda X: make_pipeline(StandardScaler(), SelectKBest(f_classif, k=30),
                                           LogisticRegression(max_iter=500, tol=1e-3,
                                                              class_weight="balanced", C=1.0)),
        "pca40": lambda X: make_pipeline(StandardScaler(), PCA(n_components=40, random_state=0),
                                         LogisticRegression(max_iter=500, tol=1e-3,
                                                            class_weight="balanced", C=1.0)),
        "lda": lambda X: make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto")),
        "svm": lambda X: make_pipeline(StandardScaler(),
                                       SVC(kernel="linear", C=0.1, class_weight="balanced")),
    }


def _proba(mdl, X):
    if hasattr(mdl, "predict_proba"):
        return mdl.predict_proba(X)
    d = mdl.decision_function(X)
    d = d - d.max(axis=1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(axis=1, keepdims=True)


def oof_proba(mk, X, y):
    P = np.empty((len(y), 3))
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        mdl = mk(0)
        P[i] = _proba(mdl.fit(X[m], y[m]), X[i:i + 1])[0]
    return P


def report(y, pred):
    rng = np.random.default_rng(0)
    c = []
    for _ in range(2000):
        j = rng.integers(0, len(y), len(y))
        if len(np.unique(y[j])) < 2:
            continue
        c.append(balanced_accuracy_score(y[j], pred[j]))
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"ba": float(balanced_accuracy_score(y, pred)),
            "ba_ci95": [float(np.percentile(c, 2.5)), float(np.percentile(c, 97.5))],
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--deriv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    R = np.load(args.raw)
    D = np.load(args.deriv)
    y = R["y"]
    rawX = np.concatenate([R["zsubj"], R["mean"]], axis=1)
    dvX = D["zsubj"]
    out = {"schema": "adftd_ci2_dev/v1",
           "scope": "ADFTD 3 类 dev-only：两个固定集成的 LOSO 被试 bootstrap CI；无 test 评分",
           "note": "成员与聚合与 adftd_ens_dev/ens2_dev 相同；logreg 用 max_iter=500/tol=1e-3（base LOSO 不变）",
           "results": {}}
    # 跨源集成
    P = {}
    for name, mk in members_cross().items():
        X = dvX if name == "logreg_deriv" else rawX
        P[name] = oof_proba(mk, X, y)
    E = np.mean(list(P.values()), axis=0)
    out["results"]["ens_cross"] = report(y, E.argmax(axis=1))
    print("ens_cross", out["results"]["ens_cross"], flush=True)
    # raw 集成
    P = {name: oof_proba(mk, rawX, y) for name, mk in members_raw().items()}
    E = np.mean(list(P.values()), axis=0)
    out["results"]["ens_raw"] = report(y, E.argmax(axis=1))
    print("ens_raw", out["results"]["ens_raw"], flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
