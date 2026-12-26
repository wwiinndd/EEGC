#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_deriv2_dev.py — ADFTD derivatives 第二轮：把 deriv zsubj 放进候选集并嵌套（dev-only）。

背景：`runs/exp227-adftd-deriv-20261118` 发现 **deriv zsubj（官方预处理数据 + 被试内 z）
LOSO .6828**，高于 raw base .6601；但该 run 的嵌套候选集漏掉了 deriv zsubj（只有
deriv base / raw+deriv base / deriv adaptive），所以嵌套 .6556 不能回答"deriv zsubj 是否可采纳"。
本轮用已缓存特征（`feats.npz` + `deriv_feats.npz`，不再重读原始文件）：
  1. 固定口径逐候选的 70/30 与 LOSO（含配对 bootstrap vs raw base 与 vs raw zsubj）；
  2. **嵌套 LOSO**：外层留一被试；内层 StratifiedGroupKFold(5) 在候选集
     {raw base, raw zsubj, deriv zsubj, deriv base, raw zsubj⊕deriv zsubj,
      raw base⊕deriv zsubj, raw+deriv base} 里按被试选 → 无选择偏差估计；
  3. 置换检验：把 deriv zsubj 的行打乱后与 raw zsubj 拼接，检验其增量信息
     （`adftd_perm2_dev.py`，另跑）。
**test 不参与**。用法：
  `.venv/bin/python tools/adftd_deriv2_dev.py --raw runs/exp224.../feats.npz \
      --deriv runs/exp227.../deriv_feats.npz --out runs/<rid>/adftd_deriv2.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES  # noqa: E402


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def loso_pred(X, y, seed=0):
    pr = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pr[i] = int(clf().fit(X[m], y[m]).predict(X[i:i + 1])[0])
    return pr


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


def split7030(y, sid):
    tr, te = [], []
    for g in sorted(set(y.tolist())):
        gi = sorted([i for i in range(len(y)) if y[i] == g], key=lambda i: sid[i])
        k = max(1, int(round(len(gi) * 0.7)))
        tr += gi[:k]
        te += gi[k:]
    return np.array(tr), np.array(te)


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
    assert np.array_equal(y, D["y"]), "raw 与 deriv 特征被试顺序不一致"
    sid = R["sid"]
    raw_base = np.concatenate([R["zsubj"], R["mean"]], axis=1)
    raw_z = R["zsubj"]
    dv_z, dv_m = D["zsubj"], D["mean"]
    sets = {
        "raw base": raw_base,
        "raw zsubj": raw_z,
        "deriv zsubj": dv_z,
        "deriv base": np.concatenate([dv_z, dv_m], axis=1),
        "raw zsubj + deriv zsubj": np.concatenate([raw_z, dv_z], axis=1),
        "raw base + deriv zsubj": np.concatenate([raw_base, dv_z], axis=1),
        "raw+deriv base": np.concatenate([raw_base, dv_z, dv_m], axis=1),
    }
    tr, te = split7030(y, sid)
    out = {"schema": "adftd_deriv2_dev/v1",
           "scope": "ADFTD 3 类（88 人）dev-only：deriv zsubj 纳入候选后的固定/嵌套估计；无 test 评分",
           "protocol": {"features": "1 s / 256 Hz, 5 带 log bandpower",
                        "deriv_preproc": "0.5–45 Hz 带通 + A1-A2 重参考 + ASR + ICA 去眼/颌伪迹",
                        "clf": "logreg(C=1, balanced)", "splits": "70/30 + LOSO(88)",
                        "nested": "外层 LOSO；内层 StratifiedGroupKFold(5) 按被试选候选",
                        "transductive": ["raw zsubj", "deriv zsubj"]},
           "results": {}, "paid": {}}
    preds = {}
    for name, X in sets.items():
        p30 = clf().fit(X[tr], y[tr]).predict(X[te])
        pl = loso_pred(X, y)
        preds[name] = pl
        out["results"][name] = {"dim": int(X.shape[1]), "7030": metrics(y[te], p30),
                                "loso": metrics(y, pl)}
        print(f"{name:26s} dim {X.shape[1]:3d} 70/30 {out['results'][name]['7030']['ba']:.4f} "
              f"LOSO {out['results'][name]['loso']['ba']:.4f} F {out['results'][name]['loso']['per_class_recall']['F']:.3f}",
              flush=True)
    out["paid"]["vs_raw_base_loso"] = {n: paired_ci(y, p, preds["raw base"])
                                       for n, p in preds.items() if n != "raw base"}
    out["paid"]["deriv_zsubj_vs_raw_zsubj"] = paired_ci(y, preds["deriv zsubj"],
                                                        preds["raw zsubj"])

    cand = list(sets)
    pred_n = np.empty(len(y), dtype=int)
    chosen = []
    for i in range(len(y)):
        outer = np.arange(len(y)) != i
        idx = np.where(outer)[0]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        sc = {}
        for name in cand:
            X = sets[name]
            p = np.empty(len(idx), dtype=int)
            for itr, ite in sgk.split(X[idx], y[idx], groups=idx):
                p[ite] = clf().fit(X[idx][itr], y[idx][itr]).predict(X[idx][ite])
            sc[name] = float(balanced_accuracy_score(y[idx], p))
        best = max(sc.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        pred_n[i] = int(clf().fit(sets[best][outer], y[outer]).predict(sets[best][i:i + 1])[0])
    out["nested"] = {"loso": metrics(y, pred_n), "chosen_counts": dict(Counter(chosen)),
                     "paired_vs_raw_base": paired_ci(y, pred_n, preds["raw base"]),
                     "delta_vs_raw_base": float(
                         balanced_accuracy_score(y, pred_n)
                         - balanced_accuracy_score(y, preds["raw base"]))}
    print("nested LOSO", round(out["nested"]["loso"]["ba"], 4), out["nested"]["chosen_counts"],
          flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
