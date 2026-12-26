#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_ovo_dev.py — ADFTD 第十九轮：成对分类 + 概率耦合 / 两阶段（dev-only）。

诊断（`exp246`）显示：base 特征的成对可分性为 **C–A .824、C–F .688、A–F .693**，
但 3 类联合模型的 F 召回只有 .478。若这是“联合决策没利用好成对边界”，用成对模型重组合应能改善：
  1. **OvO + Bradley-Terry 耦合**：3 个成对 logreg 概率 → 解 s_i−s_j≈logit(p_ij) → softmax；
  2. **OvO + 简单投票**：score_i = Σ_j p(i beats j)；
  3. **两阶段**：stage1 C vs {A,F}，stage2 A vs F，概率相乘；
  4. 对照：3 类 logreg。
口径：base 特征（zsubj⊕mean）；外层 LOSO(88) 与固定 70/30；**test 不参与**。
用法：`.venv/bin/python tools/adftd_ovo_dev.py --raw <feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, split_7030  # noqa: E402


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=1.0))


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def pairwise_probs(Xtr, ytr, xq):
    """返回 {(i,j): p(i beats j)}，i<j。"""
    P = {}
    for i in range(3):
        for j in range(i + 1, 3):
            m = (ytr == i) | (ytr == j)
            mdl = clf().fit(Xtr[m], (ytr[m] == j).astype(int))  # 1 = j
            pj = mdl.predict_proba(xq)[0, 1]
            P[(i, j)] = 1.0 - pj                             # p(i beats j)
    return P


def bt_couple(P):
    """Bradley-Terry：s_i - s_j ≈ logit(p_ij)，固定 s_F=0，最小二乘。"""
    rows, rhs = [], []
    for (i, j), p in P.items():
        p = min(max(p, 1e-6), 1 - 1e-6)
        row = np.zeros(2)
        if i < 2:
            row[i] += 1
        if j < 2:
            row[j] -= 1
        rows.append(row)
        rhs.append(np.log(p / (1 - p)))
    A = np.asarray(rows)
    s = np.linalg.lstsq(A, np.asarray(rhs), rcond=None)[0]
    s = np.concatenate([s, [0.0]])
    s = s - s.max()
    return np.exp(s) / np.exp(s).sum()


def vote_couple(P):
    s = np.zeros(3)
    for (i, j), p in P.items():
        s[i] += p
        s[j] += 1 - p
    return s / s.sum()


def hier_probs(Xtr, ytr, xq):
    """两阶段：C vs {A,F}；A vs F。"""
    m1 = np.ones(len(ytr), dtype=bool)
    mdl1 = clf().fit(Xtr[m1], (ytr[m1] != 0).astype(int))  # 1 = 异常
    p_abn = mdl1.predict_proba(xq)[0, 1]
    m2 = (ytr == 1) | (ytr == 2)
    mdl2 = clf().fit(Xtr[m2], (ytr[m2] == 2).astype(int))  # 1 = F
    p_f_given_abn = mdl2.predict_proba(xq)[0, 1]
    return np.array([1 - p_abn, p_abn * (1 - p_f_given_abn), p_abn * p_f_given_abn])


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
    out = {"schema": "adftd_ovo_dev/v1",
           "scope": "ADFTD 3 类 dev-only：成对分类耦合 + 两阶段；无 test 评分",
           "protocol": {"features": "base zsubj⊕mean", "clf": "logreg(C=1, balanced)",
                        "cv": "LOSO(88) + 固定 70/30",
                        "couplings": ["3class", "ovo_bt", "ovo_vote", "hierarchical"]},
           "results": {}}
    probs = {k: np.empty((n, 3)) for k in ("3class", "ovo_bt", "ovo_vote", "hierarchical")}
    for i in range(n):
        tr = np.arange(n) != i
        Xtr, ytr = X[tr], y[tr]
        xq = X[i:i + 1]
        probs["3class"][i] = clf().fit(Xtr, ytr).predict_proba(xq)[0]
        P = pairwise_probs(Xtr, ytr, xq)
        probs["ovo_bt"][i] = bt_couple(P)
        probs["ovo_vote"][i] = vote_couple(P)
        probs["hierarchical"][i] = hier_probs(Xtr, ytr, xq)
        if (i + 1) % 20 == 0:
            print(f"  loso {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    for k, P in probs.items():
        pred = P.argmax(axis=1)
        out["results"][k] = metrics(y, pred)
        print(f"{k:12s} LOSO {out['results'][k]['ba']:.4f} "
              f"recall {out['results'][k]['per_class_recall']}", flush=True)

    # 固定 70/30
    items = __import__("adftd_rf", fromlist=["subjects"]).subjects()
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    out["results"]["70_30"] = {}
    rng = {}
    P30 = {k: np.empty((len(te), 3)) for k in probs}
    for k in probs:
        model = clf().fit(X[tr], y[tr]) if k == "3class" else None
        for j, i in enumerate(te):
            if k == "3class":
                P30[k][j] = model.predict_proba(X[i:i + 1])[0]
            elif k == "hierarchical":
                P30[k][j] = hier_probs(X[tr], y[tr], X[i:i + 1])
            else:
                Pp = pairwise_probs(X[tr], y[tr], X[i:i + 1])
                P30[k][j] = bt_couple(Pp) if k == "ovo_bt" else vote_couple(Pp)
        pred = P30[k].argmax(axis=1)
        out["results"]["70_30"][k] = {"ba": float(balanced_accuracy_score(y[te], pred)),
                                      "per_class_recall": {
                                          CLASSES[c]: float((pred[y[te] == c] == c).mean())
                                          for c in range(3)}}
        print(f"{k:12s} 70/30 {out['results']['70_30'][k]['ba']:.4f}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
