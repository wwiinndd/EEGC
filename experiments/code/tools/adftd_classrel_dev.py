#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_classrel_dev.py — ADFTD 第二十轮：类别关系建模（非 DL，dev-only）。

思路：3 类不是对称的——C 是正常，A/F 是两种痴呆亚型；诊断显示 C–A .824、C–F .688、A–F .693。
本轮先**量化类别关系**，再把关系结构纳入决策：
  1. **类关系矩阵**：类均值、合并协方差（shrinkage）、Mahalanobis/Fisher/Hellinger 距离、
     3 类 LOSO 混淆亲和度；并检验“F 是否位于 C 与 A 之间”（严重度序 C<F<A，MMSE 上 C30/F22/A18）；
  2. **序数回归（cumulative 2-cut）**：C vs {F,A} 与 {C,F} vs A 两个二分类，按序数分解出 3 类概率；
  3. **三种二叉决策树**：C/(A,F)、A/(C,F)、F/(C,A)，各自两阶段；
  4. **嵌套选型**：{3 类, 3 棵树, 序数} 用内层 5 折选，给无选择偏差估计；
  5. **成对概率 stacking**：以 3 个成对概率 + C-vs-rest 概率为元特征，元 logreg（内层 OOF）。
口径：base（zsubj⊕mean）；LOSO(88) + 固定 70/30；**test 不参与**。
用法：`.venv/bin/python tools/adftd_classrel_dev.py --raw <feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, split_7030  # noqa: E402


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=1.0))


def proba(mdl, X):
    return mdl.predict_proba(X)


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def pair_prob(Xtr, ytr, xq, a, b):
    m = (ytr == a) | (ytr == b)
    mdl = clf().fit(Xtr[m], (ytr[m] == b).astype(int))
    return mdl.predict_proba(xq)[:, 1]                 # P(b)（支持批量）


def tree_probs(Xtr, ytr, xq, root):
    """二叉决策树：root 先 vs 其余，再在其余两类间分。返回 3 类概率。"""
    others = [c for c in range(3) if c != root]
    # stage1 = root vs {others}
    mdl1 = clf().fit(Xtr, (ytr != root).astype(int))
    p_not_root = mdl1.predict_proba(xq)[0, 1]
    m2 = (ytr == others[0]) | (ytr == others[1])
    mdl2 = clf().fit(Xtr[m2], (ytr[m2] == others[1]).astype(int))
    p_second = mdl2.predict_proba(xq)[0, 1]
    p = np.zeros(3)
    p[root] = 1 - p_not_root
    p[others[0]] = p_not_root * (1 - p_second)
    p[others[1]] = p_not_root * p_second
    return p


def ordinal_probs(Xtr, ytr, xq):
    """序数 C < F < A（严重度）：cut1 = C vs {F,A}，cut2 = {C,F} vs A。"""
    mdl1 = clf().fit(Xtr, (ytr != 0).astype(int))
    p1 = mdl1.predict_proba(xq)[0, 1]                  # P(y >= F)
    mdl2 = clf().fit(Xtr, (ytr == 2).astype(int))      # {C,F} vs A
    p2 = mdl2.predict_proba(xq)[0, 1]                  # P(y >= A)
    p = np.array([1 - p1, max(p1 - p2, 0.0), p2])
    s = p.sum()
    return p / s if s > 0 else np.array([1 / 3, 1 / 3, 1 / 3])


def class_rel_diagnostics(X, y):
    """类关系矩阵：均值/合并协方差/Mahalanobis/Fisher/Hellinger（高斯近似）。"""
    d = X.shape[1]
    mu = {c: X[y == c].mean(axis=0) for c in range(3)}
    cov = {c: np.cov(X[y == c], rowvar=False) for c in range(3)}
    # 合并协方差 + shrinkage
    pooled = sum(cov[c] * (y == c).sum() for c in range(3)) / len(y)
    pooled = (1 - 0.1) * pooled + 0.1 * np.trace(pooled) / d * np.eye(d)
    inv = np.linalg.pinv(pooled)
    out = {"class_mean_norm": {CLASSES[c]: float(np.linalg.norm(mu[c])) for c in range(3)},
           "mahalanobis": {}, "fisher": {}, "hellinger": {}, "centroid_l2": {}}
    for i in range(3):
        for j in range(i + 1, 3):
            diff = mu[i] - mu[j]
            maha = float(np.sqrt(diff @ inv @ diff))
            fisher = float((diff @ diff) / (np.trace(cov[i]) + np.trace(cov[j]) + 1e-20))
            # 高斯 Hellinger 近似（同协方差 pooled）
            bc = np.exp(-0.125 * (diff @ inv @ diff))
            hell = float(np.sqrt(max(1 - bc, 0.0)))
            key = f"{CLASSES[i]}-{CLASSES[j]}"
            out["mahalanobis"][key] = maha
            out["fisher"][key] = fisher
            out["hellinger"][key] = hell
            out["centroid_l2"][key] = float(np.linalg.norm(diff))
    return out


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
    out = {"schema": "adftd_classrel_dev/v1",
           "scope": "ADFTD 3 类 dev-only：类别关系量化 + 序数/树/成对 stacking；无 test 评分",
           "protocol": {"features": "base zsubj⊕mean", "clf": "logreg(C=1, balanced)",
                        "cv": "LOSO(88) + 70/30 + 嵌套选型"},
           "class_relations": class_rel_diagnostics(X, y),
           "results": {}, "nested": {}, "paid": {}}
    print(json.dumps(out["class_relations"], ensure_ascii=False, indent=1), flush=True)

    # 固定模型：3class / ordinal / 3 trees
    models = {
        "3class": lambda Xtr, ytr, xq: proba(clf().fit(Xtr, ytr), xq)[0],
        "ordinal_C_F_A": ordinal_probs,
        "tree_C_vs_AF": lambda Xtr, ytr, xq: tree_probs(Xtr, ytr, xq, 0),
        "tree_A_vs_CF": lambda Xtr, ytr, xq: tree_probs(Xtr, ytr, xq, 1),
        "tree_F_vs_CA": lambda Xtr, ytr, xq: tree_probs(Xtr, ytr, xq, 2),
    }
    Probs = {k: np.empty((n, 3)) for k in models}
    for i in range(n):
        tr = np.arange(n) != i
        for k, fn in models.items():
            Probs[k][i] = fn(X[tr], y[tr], X[i:i + 1])
        if (i + 1) % 20 == 0:
            print(f"  loso {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    for k, P in Probs.items():
        out["results"][k] = metrics(y, P.argmax(axis=1))
        print(f"{k:14s} LOSO {out['results'][k]['ba']:.4f} "
              f"F {out['results'][k]['per_class_recall']['F']:.3f}", flush=True)

    # 嵌套选型：3class / ordinal / 3 trees
    cand = list(models)
    pred_n = np.empty(n, dtype=int)
    chosen = []
    for i in range(n):
        outer = np.arange(n) != i
        idx = np.where(outer)[0]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        sc = {}
        for k in cand:
            p = np.empty((len(idx), 3))
            for itr, ite in sgk.split(X[idx], y[idx], groups=idx):
                p[ite] = models[k](X[idx][itr], y[idx][itr], X[idx][ite])
            sc[k] = float(balanced_accuracy_score(y[idx], p.argmax(axis=1)))
        best = max(sc.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        pred_n[i] = int(models[best](X[outer], y[outer], X[i:i + 1]).argmax())
    from collections import Counter
    out["nested"] = {"loso": metrics(y, pred_n), "chosen_counts": dict(Counter(chosen))}
    print("nested LOSO", round(out["nested"]["loso"]["ba"], 4), dict(Counter(chosen)), flush=True)

    # 成对概率 stacking：内层 OOF 生成元特征
    pred_st = np.empty(n, dtype=int)
    for i in range(n):
        tr = np.where(np.arange(n) != i)[0]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        Ztr = np.empty((len(tr), 4))
        for itr, ite in sgk.split(X[tr], y[tr], groups=tr):
            Xa, ya = X[tr][itr], y[tr][itr]
            for j, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
                Ztr[ite, j] = pair_prob(Xa, ya, X[tr][ite], a, b)
            m1 = (ya != 0).astype(int)
            mdl = clf().fit(Xa, m1)
            Ztr[ite, 3] = mdl.predict_proba(X[tr][ite])[:, 1]
        meta = clf().fit(Ztr, y[tr])
        zq = np.empty(4)
        for j, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
            zq[j] = pair_prob(X[tr], y[tr], X[i:i + 1], a, b)[0]
        m1 = (y[tr] != 0).astype(int)
        zq[3] = clf().fit(X[tr], m1).predict_proba(X[i:i + 1])[0, 1]
        pred_st[i] = int(meta.predict(zq[None, :])[0])
        if (i + 1) % 20 == 0:
            print(f"  stack {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    out["results"]["pairwise_stacking"] = metrics(y, pred_st)
    print("pairwise_stacking LOSO", round(out["results"]["pairwise_stacking"]["ba"], 4), flush=True)

    # 70/30
    items = __import__("adftd_rf", fromlist=["subjects"]).subjects()
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    out["results"]["70_30"] = {}
    for k, fn in models.items():
        P = np.stack([fn(X[tr], y[tr], X[i:i + 1]) for i in te])
        out["results"]["70_30"][k] = metrics(y[te], P.argmax(axis=1))
        print(f"{k:14s} 70/30 {out['results']['70_30'][k]['ba']:.4f}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
