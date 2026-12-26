#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_calib_dev.py — ADFTD 第十轮：分类器/正则化扫描 + BA 决策校准（dev-only）。

背景：表示层（1 s / 256 Hz / zsubj⊕mean）已被多轮证明是最优族（LOSO .6601），
本轮只动**决策层**，且全部用缓存特征 `runs/exp224-.../feats.npz`：
  1. **分类器/正则化扫描**（base 与 base+ratio）：logreg C 网格、LDA shrinkage、
     线性 SVM C 网格、PCA(n)+logreg、SelectKBest(k)+logreg（选择器在 CV 内 fit）；
  2. **嵌套 LOSO 选模型**：外层 LOSO，内层 5 折按被试选配置 → 无选择偏差估计；
  3. **BA 决策校准**：多类概率乘性权重 w=(e^a,1,e^c)，在内层 OOF 上最大化 BA，
     应用到外层留出被试；另给"全数据 OOF 校准"的上界参考。
**test 不参与**。用法：`.venv/bin/python tools/adftd_calib_dev.py --feats <feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, split_7030  # noqa: E402


def proba(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)
    d = m.decision_function(X)
    d = d - d.max(axis=1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(axis=1, keepdims=True)


CONFIGS = {
    "logreg_C0.03": lambda: make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, class_weight="balanced", C=0.03)),
    "logreg_C0.1": lambda: make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, class_weight="balanced", C=0.1)),
    "logreg_C0.3": lambda: make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, class_weight="balanced", C=0.3)),
    "logreg_C1": lambda: make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, class_weight="balanced", C=1.0)),
    "logreg_C3": lambda: make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=5000, class_weight="balanced", C=3.0)),
    "lda_shrink": lambda: make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto")),
    "svm_lin_C0.1": lambda: make_pipeline(StandardScaler(), SVC(
        kernel="linear", C=0.1, class_weight="balanced")),
    "svm_lin_C1": lambda: make_pipeline(StandardScaler(), SVC(
        kernel="linear", C=1.0, class_weight="balanced")),
    "pca20_logreg": lambda: make_pipeline(StandardScaler(), PCA(n_components=20, random_state=0),
                                          LogisticRegression(max_iter=5000,
                                                             class_weight="balanced", C=1.0)),
    "pca40_logreg": lambda: make_pipeline(StandardScaler(), PCA(n_components=40, random_state=0),
                                          LogisticRegression(max_iter=5000,
                                                             class_weight="balanced", C=1.0)),
    "kbest30_logreg": lambda: make_pipeline(StandardScaler(), SelectKBest(f_classif, k=30),
                                            LogisticRegression(max_iter=5000,
                                                               class_weight="balanced", C=1.0)),
    "kbest60_logreg": lambda: make_pipeline(StandardScaler(), SelectKBest(f_classif, k=60),
                                            LogisticRegression(max_iter=5000,
                                                               class_weight="balanced", C=1.0)),
}


def loso_proba(cfg, X, y):
    pr = np.empty((len(y), 3))
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        mdl = CONFIGS[cfg]().fit(X[m], y[m])
        pr[i] = proba(mdl, X[i:i + 1])[0]
    return pr


def tune_weights(probs, y, grid=np.linspace(-1.0, 1.0, 21)):
    """在 OOF 概率上搜 (a,c)，w=(e^a,1,e^c)，最大化 BA。返回 (a,c,best_ba)。"""
    a, c = np.meshgrid(grid, grid)
    a, c = a.ravel(), c.ravel()
    lp = np.log(np.clip(probs, 1e-9, 1))
    best = (-1.0, 0.0, 0.0)
    for ai, ci in zip(a, c):
        s = lp + np.array([ai, 0.0, ci])
        pred = s.argmax(axis=1)
        ba = balanced_accuracy_score(y, pred)
        if ba > best[0]:
            best = (ba, float(ai), float(ci))
    return best[1], best[2], best[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    d = np.load(args.feats)
    y = d["y"]
    sets = {"base": np.concatenate([d["zsubj"], d["mean"]], axis=1),
            "base+ratio": np.concatenate([d["zsubj"], d["mean"], d["ratio"]], axis=1)}
    items_sid = d["sid"]
    order = np.argsort(items_sid)
    # 70/30：与 adftd_1s_dev.split_7030 相同的按组排序切分
    tr, te = [], []
    for g in sorted(set(y.tolist())):
        gi = sorted([i for i in range(len(y)) if y[i] == g], key=lambda i: items_sid[i])
        k = max(1, int(round(len(gi) * 0.7)))
        tr += gi[:k]
        te += gi[k:]
    tr, te = np.array(tr), np.array(te)

    out = {"schema": "adftd_calib_dev/v1",
           "scope": "ADFTD 3 类（88 人）dev-only：决策层扫描 + 嵌套选型 + BA 校准；无 test 评分",
           "feats": str(args.feats),
           "results": {}, "nested_model": {}, "calibration": {}}

    for sname, X in sets.items():
        out["results"][sname] = {}
        for cfg in CONFIGS:
            mdl = CONFIGS[cfg]().fit(X[tr], y[tr])
            p30 = proba(mdl, X[te])
            ba30 = float(balanced_accuracy_score(y[te], p30.argmax(axis=1)))
            pr = loso_proba(cfg, X, y)
            bal = float(balanced_accuracy_score(y, pr.argmax(axis=1)))
            out["results"][sname][cfg] = {"7030": ba30, "loso": bal}
            print(f"{sname:11s} {cfg:16s} 70/30 {ba30:.4f} LOSO {bal:.4f}", flush=True)

    # 嵌套 LOSO 选模型（只在 base 上）
    X = sets["base"]
    cfgs = list(CONFIGS)
    pred = np.empty(len(y), dtype=int)
    chosen = []
    for i in range(len(y)):
        outer = np.arange(len(y)) != i
        idx = np.where(outer)[0]
        yin = y[idx]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        sc = {}
        for cfg in cfgs:
            p = np.empty((len(idx), 3))
            for itr, ite in sgk.split(X[idx], yin, groups=idx):
                m = CONFIGS[cfg]().fit(X[idx][itr], yin[itr])
                p[ite] = proba(m, X[idx][ite])
            sc[cfg] = float(balanced_accuracy_score(yin, p.argmax(axis=1)))
        best = max(sc.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        pred[i] = int(CONFIGS[best]().fit(X[outer], y[outer]).predict(X[i:i + 1])[0])
    from collections import Counter
    out["nested_model"] = {"loso": float(balanced_accuracy_score(y, pred)),
                           "chosen_counts": dict(Counter(chosen))}
    print("nested model selection LOSO", round(out["nested_model"]["loso"], 4),
          out["nested_model"]["chosen_counts"], flush=True)

    # BA 校准（嵌套）：外层 LOSO，内层 5 折 OOF 上调 (a,c)
    predc = np.empty(len(y), dtype=int)
    wt = []
    for i in range(len(y)):
        outer = np.arange(len(y)) != i
        idx = np.where(outer)[0]
        yin = y[idx]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        p = np.empty((len(idx), 3))
        for itr, ite in sgk.split(X[idx], yin, groups=idx):
            m = CONFIGS["logreg_C1"]().fit(X[idx][itr], yin[itr])
            p[ite] = proba(m, X[idx][ite])
        a, c, bain = tune_weights(p, yin)
        wt.append((a, c, bain))
        mdl = CONFIGS["logreg_C1"]().fit(X[outer], y[outer])
        ph = np.log(np.clip(proba(mdl, X[i:i + 1])[0], 1e-9, 1)) + np.array([a, 0.0, c])
        predc[i] = int(ph.argmax())
    ba_plain = out["results"]["base"]["logreg_C1"]["loso"]
    out["calibration"]["nested"] = {
        "loso": float(balanced_accuracy_score(y, predc)),
        "delta_vs_plain": float(balanced_accuracy_score(y, predc) - ba_plain),
        "mean_weights": [float(np.mean([w[0] for w in wt])),
                         float(np.mean([w[1] for w in wt]))],
        "per_class_recall": {CLASSES[k]: float((predc[y == k] == k).mean()) for k in range(3)}}
    print("calibrated nested LOSO", round(out["calibration"]["nested"]["loso"], 4),
          "delta", round(out["calibration"]["nested"]["delta_vs_plain"], 4), flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
