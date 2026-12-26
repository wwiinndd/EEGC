#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_score_dev.py — ADFTD 第二十一轮：评分 + 阈值（序数/一维判别）vs argmax（dev-only）。

问题：LOSO 现在用 3 类概率 argmax；若改成“一维评分 + 两个阈值”，是否有提升、是否更有区分度？
做法（外层 LOSO 不变，阈值只用内层 OOF 调，避免泄漏）：
  1. **severity 评分**：s = P(F) + 2·P(A)（按严重度序 C<F<A 的期望）；
  2. **序数评分**：s = P(y≥F) + P(y≥A)（两个 cumulative cut 之和，范围 0–2）；
  3. **LDA 一维判别**：3 类 LDA 的第一判别轴；
  对每个评分，在内层 OOF 上搜索 t1<t2 最大化 BA，再套到外层留出被试。
另报**阈值无关的区分度**：OOF 评分对 C vs {A,F}、F vs {C,A}、A vs F 的 AUC，
以及评分与严重度序（C=0,F=1,A=2）的 Spearman 相关。
对照：3 类 argmax（.6601）与嵌套 BA 校准（.6746）。**test 不参与**。
用法：`.venv/bin/python tools/adftd_score_dev.py --raw <feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES  # noqa: E402

ORD = np.array([0, 1, 2])  # 严重度：C=0 < F=1 < A=2


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=1.0))


def lda1():
    return make_pipeline(StandardScaler(), LDA(n_components=1))


def scores_from_probs(P):
    """P (n,3) 列顺序 C,A,F → 三种一维评分。"""
    sev = P[:, 2] + 2 * P[:, 1]                       # C<F<A
    ordi = (P[:, 1] + P[:, 2]) + P[:, 2]              # P(≥F)+P(≥A)
    return sev, ordi


def tune_thresholds(s, y, grid=np.linspace(0.02, 0.98, 49)):
    """在评分 s 上搜 t1<t2 最大化 BA：s<t1→C, t1≤s<t2→F, ≥t2→A。"""
    q = np.quantile(s, grid)
    q = np.unique(q)
    best = (-1.0, q[0], q[-1])
    for i in range(len(q) - 1):
        for j in range(i + 1, len(q)):
            pred = np.where(s < q[i], 0, np.where(s < q[j], 1, 2))
            ba = balanced_accuracy_score(y, pred)
            if ba > best[0]:
                best = (ba, q[i], q[j])
    return best[1], best[2], best[0]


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
    out = {"schema": "adftd_score_dev/v1",
           "scope": "ADFTD 3 类 dev-only：一维评分 + 阈值 vs argmax；无 test 评分",
           "protocol": {"features": "base zsubj⊕mean", "outer": "LOSO(88)",
                        "inner": "SGKF(5, seed=0) 调阈值", "ordering": "C<F<A"},
           "results": {}, "discrimination": {}}
    oof = {"sev": np.empty(n), "ordi": np.empty(n), "lda": np.empty(n),
           "argmax_pred": np.empty(n, dtype=int)}
    pred_thr = {k: np.empty(n, dtype=int) for k in ("sev", "ordi", "lda")}
    for i in range(n):
        tr = np.where(np.arange(n) != i)[0]
        ytr = y[tr]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        # 内层 OOF 概率 / 评分
        Pin = np.empty((len(tr), 3))
        Sin = np.empty((len(tr), 2))
        Lin = np.empty(len(tr))
        for itr, ite in sgk.split(X[tr], ytr, groups=tr):
            Xa, ya = X[tr][itr], ytr[itr]
            Pin[ite] = clf().fit(Xa, ya).predict_proba(X[tr][ite])
            Sin[ite] = np.column_stack(scores_from_probs(Pin[ite]))
            lda = lda1().fit(Xa, ya)
            v = lda.transform(X[tr][ite]).ravel()
            if np.corrcoef(v, ORD[ytr[ite]])[0, 1] < 0:
                v = -v
            Lin[ite] = v
        # 外层：全部训练集重训 → 留出被试
        Pe = clf().fit(X[tr], ytr).predict_proba(X[i:i + 1])[0]
        se, orr = scores_from_probs(Pe[None, :])
        lda_out = lda1().fit(X[tr], ytr)
        le = float(lda_out.transform(X[i:i + 1]).ravel()[0])
        if np.corrcoef(lda_out.transform(X[tr]).ravel(), ORD[ytr])[0, 1] < 0:
            le = -le
        # 调阈值并预测
        for name, s_in, s_out in (("sev", Sin[:, 0], float(se[0])),
                                  ("ordi", Sin[:, 1], float(orr[0])),
                                  ("lda", Lin, le)):
            t1, t2, _ = tune_thresholds(s_in, ytr)
            pred_thr[name][i] = 0 if s_out < t1 else (1 if s_out < t2 else 2)
        oof["sev"][i], oof["ordi"][i], oof["lda"][i] = float(se[0]), float(orr[0]), le
        oof["argmax_pred"][i] = int(Pe.argmax())
        if (i + 1) % 20 == 0:
            print(f"  loso {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)

    def met(pred):
        rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
        return {"ba": float(balanced_accuracy_score(y, pred)),
                "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}

    out["results"]["argmax"] = met(oof["argmax_pred"])
    for name in ("sev", "ordi", "lda"):
        out["results"][name] = met(pred_thr[name])
        print(f"{name:5s} threshold BA {out['results'][name]['ba']:.4f} {out['results'][name]['per_class_recall']}",
              flush=True)
    print("argmax BA", round(out["results"]["argmax"]["ba"], 4), flush=True)

    # 阈值无关区分度：AUC + Spearman
    def auc(mask_pos, score):
        try:
            return float(roc_auc_score(mask_pos.astype(int), score))
        except ValueError:
            return None
    for name in ("sev", "ordi", "lda"):
        s = oof[name]
        m_ac = (y == 0) | (y == 2)
        d = {"auc_C_vs_AF": auc(y != 0, s),
             "auc_F_vs_CA": auc(y == 1, s),
             "auc_A_vs_F": auc(y[y != 0] == 2, s[y != 0]),
             "auc_A_vs_C": auc(y[m_ac] == 2, s[m_ac]),
             "spearman_with_severity": float(spearmanr(s, ORD[y]).statistic)}
        out["discrimination"][name] = d
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()},
              flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
