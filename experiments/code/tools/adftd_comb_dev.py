#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_comb_dev.py — ADFTD 第二十四轮：把 A–F 优化并入三分类两阶段（dev-only）。

背景：A–F 专项（`EXP-204`）发现 deriv / kbest10 在 A/F 子集上更好（LOSO .77/.75；20×70/30 .67/.66），
但完整两阶段里 stage2=deriv 的 LOSO .7573 没有迁移到 20×70/30（.6665）。
本轮系统组合 **stage1 = C vs {A,F}**、**stage2 = A vs F** 的特征方案，并用 20×70/30 判断是否稳定：
  stage2 ∈ {raw, deriv, raw_kbest10, deriv_kbest10, raw_frontotemporal, raw⊕deriv_kbest10}
  stage1 ∈ {raw, deriv}
口径：base = zsubj⊕mean；折内 StandardScaler / SelectKBest；决策 = 两阶段 0.5 argmax；**test 不参与**。
用法：`.venv/bin/python tools/adftd_comb_dev.py --raw <feats.npz> --deriv <deriv.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES  # noqa: E402
from adftd_rf import CH  # noqa: E402

FT = ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz", "T3", "T4", "T5", "T6"]


def clf(k=None):
    steps = [StandardScaler()]
    if k:
        steps.append(SelectKBest(f_classif, k=k))
    steps.append(LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0))
    return make_pipeline(*steps)


def ft_mask():
    idx = [CH.index(c) for c in FT]
    return np.array([b * 19 + i for b in range(5) for i in idx])


def two_stage_pred(tr, te, Xs, Xt, y, k=None):
    """Xs: 训练集特征块；Xt: 测试集对应块。"""
    ytr = y[tr]
    s1 = clf().fit(Xs["s1"], ytr != 0)
    m = (ytr == 1) | (ytr == 2)
    s2 = clf(k).fit(Xs["s2"][m], (ytr[m] == 2))
    p1 = s1.predict_proba(Xt["s1"])[:, 1]
    p2 = s2.predict_proba(Xt["s2"])[:, 1]
    return np.where(p1 < .5, 0, np.where(p2 < .5, 1, 2)), p2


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
    raw = np.concatenate([R["zsubj"], R["mean"]], axis=1)
    dv = D["zsubj"]
    ft = raw[:, np.concatenate([ft_mask(), ft_mask() + 95])]
    feats = {"raw": raw, "deriv": dv, "raw_kbest10": raw, "deriv_kbest10": dv,
             "raw_frontotemporal": ft, "rawderiv_kbest10": np.concatenate([raw, dv], axis=1)}
    variants = [
        ("raw", "raw", None), ("raw", "deriv", None), ("raw", "raw_kbest10", 10),
        ("raw", "deriv_kbest10", 10), ("raw", "raw_frontotemporal", None),
        ("raw", "rawderiv_kbest10", 10), ("deriv", "deriv", None),
    ]
    n = len(y)
    out = {"schema": "adftd_comb_dev/v1",
           "scope": "ADFTD 3 类 dev-only：A–F 优化并入两阶段；无 test 评分",
           "protocol": {"stage1": "C vs {A,F}", "stage2": "A vs F",
                        "decision": "两阶段 0.5 argmax", "cv": "LOSO(88) + 20×70/30"},
           "results": {}}
    for s1name, s2name, k in variants:
        tag = f"{s1name}|{s2name}" + (f"|k{k}" if k else "")
        pr = np.empty(n, dtype=int)
        pF = np.empty(n)
        for i in range(n):
            m = np.arange(n) != i
            Xs = {"s1": feats[s1name][m], "s2": feats[s2name][m]}
            Xt = {"s1": feats[s1name][i:i + 1], "s2": feats[s2name][i:i + 1]}
            _p, _pf = two_stage_pred(m, np.array([i]), Xs, Xt, y, k)
            pr[i] = int(_p[0]); pF[i] = float(_pf[0])
        rec = recall_score(y, pr, labels=[0, 1, 2], average=None, zero_division=0)
        # 20×70/30
        sss = StratifiedShuffleSplit(n_splits=20, test_size=0.3, random_state=0)
        bas = []
        for tr, te in sss.split(raw, y):
            Xs = {"s1": feats[s1name][tr], "s2": feats[s2name][tr]}
            Xt = {"s1": feats[s1name][te], "s2": feats[s2name][te]}
            p, _ = two_stage_pred(tr, te, Xs, Xt, y, k)
            bas.append(balanced_accuracy_score(y[te], p))
        out["results"][tag] = {
            "loso_ba": float(balanced_accuracy_score(y, pr)),
            "loso_per_class": {CLASSES[j]: float(rec[j]) for j in range(3)},
            "7030_mean": float(np.mean(bas)), "7030_sd": float(np.std(bas, ddof=1))}
        print(f"{tag:28s} LOSO {out['results'][tag]['loso_ba']:.4f} "
              f"F {out['results'][tag]['loso_per_class']['F']:.3f} "
              f"20x70/30 {out['results'][tag]['7030_mean']:.4f}±{out['results'][tag]['7030_sd']:.4f}",
              flush=True)
    # 3 类对照
    pr = np.empty(n, dtype=int)
    for i in range(n):
        m = np.arange(n) != i
        pr[i] = int(clf().fit(raw[m], y[m]).predict(raw[i:i + 1])[0])
    sss = StratifiedShuffleSplit(n_splits=20, test_size=0.3, random_state=0)
    bas = []
    for tr, te in sss.split(raw, y):
        bas.append(balanced_accuracy_score(y[te], clf().fit(raw[tr], y[tr]).predict(raw[te])))
    out["results"]["3class"] = {"loso_ba": float(balanced_accuracy_score(y, pr)),
                                "7030_mean": float(np.mean(bas)),
                                "7030_sd": float(np.std(bas, ddof=1))}
    print("3class LOSO", round(out["results"]["3class"]["loso_ba"], 4),
          "20x70/30", round(out["results"]["3class"]["7030_mean"], 4), flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
