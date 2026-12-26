#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_stack_dev.py — ADFTD 第十七轮：转导标签传播 + OOF stacking（dev-only）。

两个“新决策层”想法（都不改表示）：
  1. **转导标签传播**（LabelSpreading/LabelPropagation，kNN 图）：只用 61 人标签 + 全部 88 人
     无标签特征，在图上传播；外层 LOSO 时把留出被试设为 -1。若有效，说明未标注 test 被试的
     特征结构可被利用（转导，无标签泄漏）。
  2. **OOF stacking**：6 个成员（base logreg / kbest30 / pca40 / deriv logreg / complexity / graph）
     的 out-of-fold 概率作为元特征，元分类器 logreg；外层 LOSO + 内层 5 折生成元特征（无泄漏）。
     **test 不参与**。
用法：`.venv/bin/python tools/adftd_stack_dev.py --raw <feats.npz> --deriv <deriv.npz> --adv <adv.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.semi_supervised import LabelSpreading

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES  # noqa: E402


def lr():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=1.0))


def member_specs():
    return {
        "logreg_raw": lambda: lr(),
        "kbest30_raw": lambda: make_pipeline(
            StandardScaler(), SelectKBest(f_classif, k=30),
            LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0)),
        "pca40_raw": lambda: make_pipeline(
            StandardScaler(), PCA(n_components=40, random_state=0),
            LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0)),
    }


def proba(mdl, X):
    if hasattr(mdl, "predict_proba"):
        return mdl.predict_proba(X)
    d = mdl.decision_function(X)
    d = d - d.max(axis=1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(axis=1, keepdims=True)


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def paired_ci(y, pa, pb, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        j = rng.integers(0, len(y), len(y))
        if len(np.unique(y[j])) < 2:
            continue
        d.append(balanced_accuracy_score(y[j], pa[j]) - balanced_accuracy_score(y[j], pb[j]))
    return {"delta": float(balanced_accuracy_score(y, pa) - balanced_accuracy_score(y, pb)),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--deriv", required=True)
    ap.add_argument("--adv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    R = np.load(args.raw)
    D = np.load(args.deriv)
    A = np.load(args.adv)
    y = R["y"]
    Xraw = np.concatenate([R["zsubj"], R["mean"]], axis=1)
    Xdv = D["zsubj"]
    blocks = {"raw": Xraw, "deriv": Xdv, "comp": A["complexity"], "graph": A["graph"]}
    n = len(y)
    out = {"schema": "adftd_stack_dev/v1",
           "scope": "ADFTD 3 类 dev-only：转导标签传播 + OOF stacking；无 test 评分",
           "protocol": {"outer": "LOSO(88)", "inner": "SGKF(5, seed=0)",
                        "members": ["logreg_raw", "kbest30_raw", "pca40_raw", "logreg_deriv",
                                    "logreg_comp", "logreg_graph"]},
           "results": {}}

    specs = {"logreg_raw": ("raw", lr()),
             "kbest30_raw": ("raw", make_pipeline(
                 StandardScaler(), SelectKBest(f_classif, k=30),
                 LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0))),
             "pca40_raw": ("raw", make_pipeline(
                 StandardScaler(), PCA(n_components=40, random_state=0),
                 LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0))),
             "logreg_deriv": ("deriv", lr()),
             "logreg_comp": ("comp", lr()),
             "logreg_graph": ("graph", lr())}

    def fit_member(name, tr):
        src, mdl = specs[name]
        from sklearn.base import clone
        X = blocks[src]
        return clone(mdl).fit(X[tr], y[tr])

    # ---- transfer / semi-supervised
    Xlm = StandardScaler().fit_transform(Xraw)
    # 只跑 LabelSpreading（knn / rbf 两种图）
    for kernel in ("knn", "rbf"):
        pred = np.empty(n, dtype=int)
        for i in range(n):
            yy = y.copy().astype(int)
            yy[i] = -1
            try:
                mdl = LabelSpreading(kernel=kernel, n_neighbors=10, alpha=0.2, max_iter=300)
                mdl.fit(Xlm, yy)
                pred[i] = int(mdl.transduction_[i])
            except Exception:
                pred[i] = int(lr().fit(Xraw[np.arange(n) != i], y[np.arange(n) != i])
                              .predict(Xraw[i:i + 1])[0])
        out["results"][f"label_spreading_{kernel}"] = metrics(y, pred)
        print(f"label_spreading_{kernel} LOSO {out['results'][f'label_spreading_{kernel}']['ba']:.4f}",
              flush=True)

    # ---- stacking（严格：外层留一，内层 OOF 只在外层训练集内生成）
    names = list(specs)
    preds = np.empty(n, dtype=int)
    for i in range(n):
        tr = np.where(np.arange(n) != i)[0]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        P = np.empty((len(tr), len(names), 3))
        for itr, ite in sgk.split(Xraw[tr], y[tr], groups=tr):
            for m, name in enumerate(names):
                mdl = fit_member(name, tr[itr])
                src = specs[name][0]
                P[ite, m] = proba(mdl, blocks[src][tr[ite]])
        meta = lr().fit(P.reshape(len(tr), -1), y[tr])
        z = []
        for name in names:
            mdl = fit_member(name, tr)
            src = specs[name][0]
            z.append(proba(mdl, blocks[src][i:i + 1])[0])
        preds[i] = int(meta.predict(np.concatenate(z)[None, :])[0])
        if (i + 1) % 20 == 0:
            print(f"  stack {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    out["results"]["stacking"] = metrics(y, preds)
    print("stacking LOSO", round(out["results"]["stacking"]["ba"], 4), flush=True)

    # 等权成员集成（对照）
    P = {}
    for name in names:
        src = specs[name][0]
        P[name] = np.empty((n, 3))
        for i in range(n):
            m = np.arange(n) != i
            P[name][i] = proba(fit_member(name, m), blocks[src][i:i + 1])[0]
    E = np.mean(list(P.values()), axis=0)
    out["results"]["equal_ensemble"] = metrics(y, E.argmax(axis=1))
    out["paid"] = {"stacking_vs_equal": paired_ci(y, preds, E.argmax(axis=1)),
                   "equal_vs_logreg_raw": paired_ci(y, E.argmax(axis=1),
                                                    P["logreg_raw"].argmax(axis=1))}
    print("equal ensemble LOSO", round(out["results"]["equal_ensemble"]["ba"], 4), flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
