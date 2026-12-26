#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_twostage_dev.py — ADFTD 第二十二轮：两阶段（C vs {A,F} → A vs F）+ 阈值/校准（dev-only）。

问题：先判“正常 vs 异常”，再在异常里分 A/F，是否比 3 类联合更好？
本脚本把两阶段做成完整的**可调决策**（外层 LOSO，阈值只用内层 OOF 调）：
  - stage1：C(0) vs {A,F}(1) 的 logreg → p_abn；
  - stage2：A(1) vs F(2) 的 logreg（只在异常被试上训练）→ p_F；
  - 决策：p_abn < t1 → C；否则 p_F < t2 → A，否则 F；
  - 阈值 (t1,t2) 在内层 OOF 上网格搜索最大化 BA；另给 (0.5,0.5) 的朴素 argmax。
另报每阶段的阈值无关区分度：stage1 AUC（C vs {A,F}）、stage2 AUC（A vs F）；
以及 70/30 同口径。**test 不参与**。
用法：`.venv/bin/python tools/adftd_twostage_dev.py --raw <feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, split_7030  # noqa: E402


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=1.0))


def fit_stages(X, y):
    s1 = clf().fit(X, (y != 0).astype(int))
    m2 = (y == 1) | (y == 2)
    s2 = clf().fit(X[m2], (y[m2] == 2).astype(int))
    return s1, s2


def stage_probs(s1, s2, X):
    return s1.predict_proba(X)[:, 1], s2.predict_proba(X)[:, 1]


def decide(p1, p2, t1, t2):
    return np.where(p1 < t1, 0, np.where(p2 < t2, 1, 2))


def tune_t(t1s, t2s, p1, p2, y):
    best = (-1.0, 0.5, 0.5)
    for t1 in t1s:
        for t2 in t2s:
            ba = balanced_accuracy_score(y, decide(p1, p2, t1, t2))
            if ba > best[0]:
                best = (ba, float(t1), float(t2))
    return best[1], best[2]


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"ba": float(balanced_accuracy_score(y, pred)),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    R = np.load(args.raw)
    y = R["y"]
    X = np.concatenate([R["zsubj"], R["mean"]], axis=1)
    n = len(y)
    grid = np.linspace(0.05, 0.95, 19)
    out = {"schema": "adftd_twostage_dev/v1",
           "scope": "ADFTD 3 类 dev-only：两阶段 + 阈值（内层 OOF 调）；无 test 评分",
           "protocol": {"features": "base zsubj⊕mean", "outer": "LOSO(88)",
                        "inner": "SGKF(5, seed=0)", "thresholds": "[0.05,0.95] 19×19 网格"},
           "results": {}, "discrimination": {}}
    # 外层 OOF 阶段概率
    P1 = np.empty(n)
    P2 = np.empty(n)
    pred_naive = np.empty(n, dtype=int)
    pred_tuned = np.empty(n, dtype=int)
    for i in range(n):
        tr = np.where(np.arange(n) != i)[0]
        ytr = y[tr]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        pin1 = np.empty(len(tr))
        pin2 = np.empty(len(tr))
        for itr, ite in sgk.split(X[tr], ytr, groups=tr):
            s1, s2 = fit_stages(X[tr][itr], ytr[itr])
            pin1[ite], pin2[ite] = stage_probs(s1, s2, X[tr][ite])
        t1, t2 = tune_t(grid, grid, pin1, pin2, ytr)
        s1, s2 = fit_stages(X[tr], ytr)
        p1, p2 = stage_probs(s1, s2, X[i:i + 1])
        P1[i], P2[i] = float(p1[0]), float(p2[0])
        pred_naive[i] = decide(p1, p2, 0.5, 0.5)[0]
        pred_tuned[i] = decide(p1, p2, t1, t2)[0]
        if (i + 1) % 20 == 0:
            print(f"  loso {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    out["results"]["two_stage_argmax"] = metrics(y, pred_naive)
    out["results"]["two_stage_tuned"] = metrics(y, pred_tuned)
    out["discrimination"]["stage1_C_vs_AF_auc"] = float(roc_auc_score((y != 0).astype(int), P1))
    m = y != 0
    out["discrimination"]["stage2_A_vs_F_auc"] = float(roc_auc_score((y[m] == 2).astype(int), P2[m]))
    print("two_stage_argmax", round(out["results"]["two_stage_argmax"]["ba"], 4),
          out["results"]["two_stage_argmax"]["per_class_recall"], flush=True)
    print("two_stage_tuned ", round(out["results"]["two_stage_tuned"]["ba"], 4),
          out["results"]["two_stage_tuned"]["per_class_recall"], flush=True)
    print("AUC", out["discrimination"], flush=True)

    # 70/30
    items = __import__("adftd_rf", fromlist=["subjects"]).subjects()
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    pin1 = np.empty(len(tr))
    pin2 = np.empty(len(tr))
    for itr, ite in sgk.split(X[tr], y[tr], groups=tr):
        s1, s2 = fit_stages(X[tr][itr], y[tr][itr])
        pin1[ite], pin2[ite] = stage_probs(s1, s2, X[tr][ite])
    t1, t2 = tune_t(grid, grid, pin1, pin2, y[tr])
    s1, s2 = fit_stages(X[tr], y[tr])
    p1, p2 = stage_probs(s1, s2, X[te])
    out["results"]["70_30_argmax"] = metrics(y[te], decide(p1, p2, 0.5, 0.5))
    out["results"]["70_30_tuned"] = metrics(y[te], decide(p1, p2, t1, t2))
    print("70/30 argmax", round(out["results"]["70_30_argmax"]["ba"], 4),
          "tuned", round(out["results"]["70_30_tuned"]["ba"], 4), flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
