#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_fastval_dev.py — ADFTD 快速复核：嵌套选型稳定性 + deriv2 嵌套（dev-only）。

两部分（都用 max_iter=500, tol=1e-3；已在本机核对：base LOSO 仍为 .6601，速度约 6×）：
  A. 嵌套选型稳定性：12 个分类器配置、外层 LOSO(88)、内层 5 折、inner seed=1。
     与 `adftd_calib_dev.py` 的 seed=0（.7023）对照，判断 .7023 是否只是内层折的偶然。
  B. deriv2 嵌套：候选 {raw base, raw zsubj, deriv zsubj, deriv base,
     raw zsubj+deriv zsubj, raw base+deriv zsubj, raw+deriv base}，
     外层 LOSO、内层 5 折 seed=0，补上 `adftd_deriv2_dev.py` 因候选集漏项而未完成的部分。
**test 不参与**。用法：`.venv/bin/python tools/adftd_fastval_dev.py --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))


def lr(C=1.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=C))


FAST = {
    "logreg_C0.03": lambda: lr(0.03), "logreg_C0.1": lambda: lr(0.1),
    "logreg_C0.3": lambda: lr(0.3), "logreg_C1": lambda: lr(1.0), "logreg_C3": lambda: lr(3.0),
    "lda_shrink": lambda: make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto")),
    "svm_lin_C0.1": lambda: make_pipeline(StandardScaler(),
                                          SVC(kernel="linear", C=0.1, class_weight="balanced")),
    "svm_lin_C1": lambda: make_pipeline(StandardScaler(),
                                        SVC(kernel="linear", C=1.0, class_weight="balanced")),
    "pca20_logreg": lambda: make_pipeline(StandardScaler(), PCA(n_components=20, random_state=0),
                                          LogisticRegression(max_iter=500, tol=1e-3,
                                                             class_weight="balanced", C=1.0)),
    "pca40_logreg": lambda: make_pipeline(StandardScaler(), PCA(n_components=40, random_state=0),
                                          LogisticRegression(max_iter=500, tol=1e-3,
                                                             class_weight="balanced", C=1.0)),
    "kbest30_logreg": lambda: make_pipeline(StandardScaler(), SelectKBest(f_classif, k=30),
                                            LogisticRegression(max_iter=500, tol=1e-3,
                                                               class_weight="balanced", C=1.0)),
    "kbest60_logreg": lambda: make_pipeline(StandardScaler(), SelectKBest(f_classif, k=60),
                                            LogisticRegression(max_iter=500, tol=1e-3,
                                                               class_weight="balanced", C=1.0)),
}


def proba(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)
    d = m.decision_function(X)
    d = d - d.max(axis=1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(axis=1, keepdims=True)


def nested(X, y, cand, members, seed, tag, t0):
    pred = np.empty(len(y), dtype=int)
    chosen = []
    for i in range(len(y)):
        outer = np.arange(len(y)) != i
        idx = np.where(outer)[0]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        sc = {}
        for name in cand:
            p = np.empty((len(idx), 3))
            for itr, ite in sgk.split(X[idx], y[idx], groups=idx):
                p[ite] = proba(members[name]().fit(X[idx][itr], y[idx][itr]), X[idx][ite])
            sc[name] = float(balanced_accuracy_score(y[idx], p.argmax(axis=1)))
        best = max(sc.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        pred[i] = int(members[best]().fit(X[outer], y[outer]).predict(X[i:i + 1])[0])
        if (i + 1) % 20 == 0:
            print(f"  [{tag}] {i + 1}/{len(y)} ({time.time() - t0:.0f}s)", flush=True)
    return float(balanced_accuracy_score(y, pred)), dict(Counter(chosen))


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
    raw_base = np.concatenate([R["zsubj"], R["mean"]], axis=1)
    raw_z = R["zsubj"]
    sets = {
        "raw base": raw_base,
        "raw zsubj": raw_z,
        "deriv zsubj": D["zsubj"],
        "deriv base": np.concatenate([D["zsubj"], D["mean"]], axis=1),
        "raw zsubj + deriv zsubj": np.concatenate([raw_z, D["zsubj"]], axis=1),
        "raw base + deriv zsubj": np.concatenate([raw_base, D["zsubj"]], axis=1),
        "raw+deriv base": np.concatenate([raw_base, D["zsubj"], D["mean"]], axis=1),
    }
    out = {"schema": "adftd_fastval_dev/v1",
           "scope": "ADFTD 3 类 dev-only：嵌套选型稳定性 + deriv2 嵌套复核；无 test 评分",
           "protocol": {"clf": "logreg/svm/PCA/kbest 各配置（max_iter=500, tol=1e-3）",
                        "outer": "LOSO(88)", "inner": "StratifiedGroupKFold(5)",
                        "note": "tol/max_iter 收紧只影响收敛速度；base LOSO 仍为 .6601"},
           "partA_nested_selection": {}, "partB_deriv_nested": {}}
    ba0, ch0 = nested(raw_base, y, list(FAST), FAST, 0, "A/seed0", t0)
    print("A full/seed0 LOSO", round(ba0, 4), ch0, flush=True)
    ba1, ch1 = nested(raw_base, y, list(FAST), FAST, 1, "A/seed1", t0)
    print("A full/seed1 LOSO", round(ba1, 4), ch1, flush=True)
    out["partA_nested_selection"] = {
        "seed0": {"loso_ba": ba0, "chosen_counts": ch0},
        "seed1": {"loso_ba": ba1, "chosen_counts": ch1}}
    out["partB_deriv_nested"] = {}
    for tag, setname in (("raw_z", "raw zsubj"), ("deriv_z", "deriv zsubj"),
                         ("raw_base_plus_deriv_z", "raw base + deriv zsubj")):
        members = {"m": lambda: lr(1.0)}
        ba, ch = nested(sets[setname], y, ["m"], members, 0, f"B/{tag}", t0)
        out["partB_deriv_nested"][setname] = {"loso_ba": ba}
        print(f"B {setname:26s} LOSO {ba:.4f}", flush=True)
    # deriv 嵌套选型（7 候选，单成员 logreg）
    members = {"logreg": lambda: lr(1.0)}
    ba, ch = nested_multi(sets, y, members, t0)
    out["partB_deriv_nested"]["nested_selection_over_7"] = {"loso_ba": ba, "chosen_counts": ch}
    print("B nested(7) LOSO", round(ba, 4), ch, flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


def nested_multi(sets, y, members, t0):
    pred = np.empty(len(y), dtype=int)
    chosen = []
    for i in range(len(y)):
        outer = np.arange(len(y)) != i
        idx = np.where(outer)[0]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        sc = {}
        for name, X in sets.items():
            p = np.empty(len(idx), dtype=int)
            for itr, ite in sgk.split(X[idx], y[idx], groups=idx):
                p[ite] = members["logreg"]().fit(X[idx][itr], y[idx][itr]).predict(X[idx][ite])
            sc[name] = float(balanced_accuracy_score(y[idx], p))
        best = max(sc.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        pred[i] = int(members["logreg"]().fit(sets[best][outer], y[outer]).predict(sets[best][i:i + 1])[0])
        if (i + 1) % 20 == 0:
            print(f"  [B/nested] {i + 1}/{len(y)} ({time.time() - t0:.0f}s)", flush=True)
    return float(balanced_accuracy_score(y, pred)), dict(Counter(chosen))


if __name__ == "__main__":
    raise SystemExit(main())
