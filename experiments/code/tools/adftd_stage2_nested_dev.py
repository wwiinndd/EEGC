#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_stage2_nested_dev.py — 按预注册：stage2 候选嵌套选择后评（dev-only）。

预注册：`notes/preregistration-adftd-stage2-nested-2026-11-18.md`（运行前已写定）。
- stage1 固定 C vs {A,F}（raw base）；
- stage2 候选 9 个（raw/deriv/拼接/raw k10,k20,k30/deriv k10/拼接 k10/额颞）；
- 内层 5 折 SGKF(seed=0) 按被试，按内层 OOF 的**完整三分类 BA** 选候选；tie-break 按候选顺序；
- 外层 LOSO(88) + 20 次分层 70/30（每次切分内部同样嵌套选型）。
**test 不参与**。
用法：`.venv/bin/python tools/adftd_stage2_nested_dev.py --raw <feats.npz> --deriv <deriv.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES  # noqa: E402
from adftd_rf import CH  # noqa: E402

FT = ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz", "T3", "T4", "T5", "T6"]
PLANS = [
    ("raw", None), ("deriv", None), ("raw+deriv", None),
    ("raw", 10), ("raw", 20), ("raw", 30),
    ("deriv", 10), ("raw+deriv", 10), ("ft", None),
]
PLAN_ORDER = {p: i for i, p in enumerate(PLANS)}


def clf(k=None):
    steps = [StandardScaler()]
    if k:
        steps.append(SelectKBest(f_classif, k=k))
    steps.append(LogisticRegression(max_iter=500, tol=1e-3, class_weight="balanced", C=1.0))
    return make_pipeline(*steps)


def ft_mask():
    idx = [CH.index(c) for c in FT]
    return np.array([b * 19 + i for b in range(5) for i in idx])


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"ba": float(balanced_accuracy_score(y, pred)),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def run_two_stage(y, Xraw, feats, tr, te, stage2_plan):
    """在 tr 上训练 stage1（raw）+ stage2（plan），预测 te。"""
    ytr = y[tr]
    s1 = clf().fit(Xraw[tr], (ytr != 0))
    abn = (ytr == 1) | (ytr == 2)
    fk = feats[stage2_plan[0]]
    s2 = clf(stage2_plan[1]).fit(fk[tr][abn], (ytr[abn] == 2))
    p1 = s1.predict_proba(Xraw[te])[:, 1]
    p2 = s2.predict_proba(fk[te])[:, 1]
    return np.where(p1 < .5, 0, np.where(p2 < .5, 1, 2))


def select_stage2(y, Xraw, feats, tr):
    """内层 5 折 OOF 的完整三分类 BA → 选 stage2 候选（tie-break 按候选顺序）。"""
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    preds = {p: np.empty(len(tr), dtype=int) for p in PLANS}
    for itr, ite in sgk.split(Xraw[tr], y[tr], groups=tr):
        a, b = tr[itr], tr[ite]
        ytr = y[a]
        s1 = clf().fit(Xraw[a], (ytr != 0))
        abn = (ytr == 1) | (ytr == 2)
        p1 = s1.predict_proba(Xraw[b])[:, 1]
        for plan in PLANS:
            fk = feats[plan[0]]
            s2 = clf(plan[1]).fit(fk[a][abn], (ytr[abn] == 2))
            p2 = s2.predict_proba(fk[b])[:, 1]
            preds[plan][ite] = np.where(p1 < .5, 0, np.where(p2 < .5, 1, 2))
    scores = {p: balanced_accuracy_score(y[tr], preds[p]) for p in PLANS}
    # tie-break：分数高者优先；相同则候选顺序靠前者
    best = max(PLANS, key=lambda p: (scores[p], -PLAN_ORDER[p]))
    return best, scores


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
    mask = ft_mask()
    feats = {"raw": raw, "deriv": dv, "raw+deriv": np.concatenate([raw, dv], axis=1),
             "ft": raw[:, np.concatenate([mask, mask + 95])]}
    n = len(y)
    out = {"schema": "adftd_stage2_nested_dev/v1",
           "scope": "ADFTD 3 类 dev-only：stage2 候选嵌套选择；无 test 评分",
           "prereg": "notes/preregistration-adftd-stage2-nested-2026-11-18.md",
           "plans": [f"{p[0]}|k{p[1]}" if p[1] else p[0] for p in PLANS],
           "loso": {}, "repeated_7030": {}, "chosen_counts": {}}

    # 外层 LOSO
    pred = np.empty(n, dtype=int)
    chosen = []
    for i in range(n):
        tr = np.where(np.arange(n) != i)[0]
        best, _ = select_stage2(y, raw, feats, tr)
        chosen.append(best)
        pred[i] = int(run_two_stage(y, raw, feats, tr, np.array([i]), best)[0])
        if (i + 1) % 10 == 0:
            print(f"  loso {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    out["loso"] = metrics(y, pred)
    out["chosen_counts"] = {f"{p[0]}|k{p[1]}" if p[1] else p[0]: int(c)
                            for p, c in Counter(chosen).items()}
    print("nested LOSO", round(out["loso"]["ba"], 4), out["chosen_counts"], flush=True)

    # 20×70/30（切分内同样嵌套选型）
    sss = StratifiedShuffleSplit(n_splits=20, test_size=0.3, random_state=0)
    bas, bas_fixed = [], []
    for tr, te in sss.split(raw, y):
        best, _ = select_stage2(y, raw, feats, tr)
        p = run_two_stage(y, raw, feats, tr, te, best)
        bas.append(balanced_accuracy_score(y[te], p))
        pf = run_two_stage(y, raw, feats, tr, te, ("raw", None))
        bas_fixed.append(balanced_accuracy_score(y[te], pf))
    out["repeated_7030"] = {
        "nested_mean": float(np.mean(bas)), "nested_sd": float(np.std(bas, ddof=1)),
        "fixed_raw_mean": float(np.mean(bas_fixed)), "fixed_raw_sd": float(np.std(bas_fixed, ddof=1)),
        "delta_mean": float(np.mean(bas) - np.mean(bas_fixed)),
        "wins": int((np.array(bas) > np.array(bas_fixed)).sum()), "n": len(bas)}
    print("nested 20x70/30", round(out["repeated_7030"]["nested_mean"], 4),
          "±", round(out["repeated_7030"]["nested_sd"], 4),
          "| fixed raw", round(out["repeated_7030"]["fixed_raw_mean"], 4),
          "Δ", round(out["repeated_7030"]["delta_mean"], 4),
          "wins", out["repeated_7030"]["wins"], flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
