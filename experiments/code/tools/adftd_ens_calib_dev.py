#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_ens_calib_dev.py — ADFTD 第十五轮：固定集成的嵌套 BA 校准（dev-only）。

动机：BA 校准在单模型上给 +1.45 pp（`EXP-184`，嵌套口径）。本轮把同一校准套到两个**固定集成**上：
  - raw 5 成员（EXP-186）；跨源 4 成员（EXP-187）；
  - 外层 LOSO(88)：内层 5 折 OOF 上搜三类乘性权重 (e^a, 1, e^c) 最大化 BA，再应用到外层留出被试；
  - 同时给 70/30 版本（在 61 人内层 OOF 上调权重，应用到 27 人）。
这是无选型的固定流程（成员与聚合预先写死；只调 2 个校准参数且用内层 OOF）。**test 不参与**。
用法：`.venv/bin/python tools/adftd_ens_calib_dev.py --raw <feats.npz> --deriv <deriv_feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES  # noqa: E402


def lr(C=1.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=C))


CROSS = {
    "logreg_raw": ("raw", lr),
    "logreg_deriv": ("deriv", lr),
    "kbest30_raw": ("raw", lambda: make_pipeline(
        StandardScaler(), SelectKBest(f_classif, k=30),
        LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0))),
    "pca40_raw": ("raw", lambda: make_pipeline(
        StandardScaler(), PCA(n_components=40, random_state=0),
        LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0))),
}
RAW = {
    "logreg": ("raw", lr),
    "kbest30": ("raw", lambda: make_pipeline(
        StandardScaler(), SelectKBest(f_classif, k=30),
        LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0))),
    "pca40": ("raw", lambda: make_pipeline(
        StandardScaler(), PCA(n_components=40, random_state=0),
        LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0))),
    "lda": ("raw", lambda: make_pipeline(StandardScaler(),
                                         LDA(solver="lsqr", shrinkage="auto"))),
    "svm": ("raw", lambda: make_pipeline(StandardScaler(),
                                         SVC(kernel="linear", C=0.1, class_weight="balanced"))),
}


def proba(mdl, X):
    if hasattr(mdl, "predict_proba"):
        return mdl.predict_proba(X)
    d = mdl.decision_function(X)
    d = d - d.max(axis=1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(axis=1, keepdims=True)


def ens_proba(members, Xraw, Xdv, tr, te):
    P = []
    for name, (src, mk) in members.items():
        X = Xraw if src == "raw" else Xdv
        mdl = mk().fit(X[tr], Y[tr])
        P.append(proba(mdl, X[te]))
    return np.mean(P, axis=0)


def tune_weights(probs, y, grid=np.linspace(-1.0, 1.0, 21)):
    lp = np.log(np.clip(probs, 1e-9, 1))
    best = (-1.0, 0.0, 0.0)
    for a in grid:
        for c in grid:
            pred = (lp + np.array([a, 0.0, c])).argmax(axis=1)
            ba = balanced_accuracy_score(y, pred)
            if ba > best[0]:
                best = (ba, float(a), float(c))
    return best[1], best[2]


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


Y = None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--deriv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    global Y
    t0 = time.time()
    R = np.load(args.raw)
    D = np.load(args.deriv)
    Y = R["y"]
    Xraw = np.concatenate([R["zsubj"], R["mean"]], axis=1)
    Xdv = D["zsubj"]
    n = len(Y)
    out = {"schema": "adftd_ens_calib_dev/v1",
           "scope": "ADFTD 3 类 dev-only：固定集成的嵌套 BA 校准；无 test 评分",
           "protocol": {"outer": "LOSO(88)", "inner": "StratifiedGroupKFold(5, seed=0)",
                        "calibration": "三类乘性权重 (e^a,1,e^c)，网格 [-1,1]×21",
                        "members": {"cross": list(CROSS), "raw": list(RAW)}},
           "results": {}}

    for tag, members in (("cross", CROSS), ("raw", RAW)):
        # 未校准 OOF
        P = np.empty((n, 3))
        for i in range(n):
            tr = np.where(np.arange(n) != i)[0]
            P[i] = ens_proba(members, Xraw, Xdv, tr, np.array([i]))[0]
        ba0 = balanced_accuracy_score(Y, P.argmax(axis=1))
        # 嵌套校准
        predc = np.empty(n, dtype=int)
        ws = []
        for i in range(n):
            tr = np.where(np.arange(n) != i)[0]
            sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
            Pin = np.empty((len(tr), 3))
            for itr, ite in sgk.split(Xraw[tr], Y[tr], groups=tr):
                Pin[ite] = ens_proba(members, Xraw, Xdv, tr[itr], tr[ite])
            a, c = tune_weights(Pin, Y[tr])
            ws.append((a, c))
            lp = np.log(np.clip(P[i], 1e-9, 1)) + np.array([a, 0.0, c])
            predc[i] = int(lp.argmax())
            if (i + 1) % 20 == 0:
                print(f"  [{tag}] {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
        out["results"][tag] = {
            "uncalibrated": metrics(Y, P.argmax(axis=1)),
            "calibrated_nested": metrics(Y, predc),
            "mean_weights": [float(np.mean([w[0] for w in ws])),
                             float(np.mean([w[1] for w in ws]))],
            "delta": float(balanced_accuracy_score(Y, predc) - ba0)}
        print(tag, "uncal", round(ba0, 4), "cal", round(out["results"][tag]["calibrated_nested"]["ba"], 4),
              flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
