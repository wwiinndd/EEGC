#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_ens_dev.py — ADFTD 固定集成（dev-only）。

动机：单模型最高 LOSO .6746（kbest30 / pca40 / C3）与 base .6601 的差异在噪声内；
不做事后选型，改用**预先写死的等权概率集成**（无选择步骤，因此 LOSO 数字无选型偏差）：
  - 成员：logreg_C1、kbest30_logreg、pca40_logreg、lda_shrink、svm_lin_C0.1（均含 StandardScaler）；
  - 聚合：概率算术平均 / 对数概率平均（几何平均）；
  - 口径：70/30 与 LOSO(88)，逐类 recall，配对 bootstrap vs base logreg_C1。
**test 不参与**。用法：`.venv/bin/python tools/adftd_ens_dev.py --feats <feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, split_7030  # noqa: E402
from adftd_calib_dev import CONFIGS, proba  # noqa: E402
from adftd_rf import subjects  # noqa: E402

MEMBERS = ["logreg_C1", "kbest30_logreg", "pca40_logreg", "lda_shrink", "svm_lin_C0.1"]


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
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    d = np.load(args.feats)
    y = d["y"]
    X = np.concatenate([d["zsubj"], d["mean"]], axis=1)
    tr, te = split_7030(subjects())
    tr, te = np.array(tr), np.array(te)
    out = {"schema": "adftd_ens_dev/v1",
           "scope": "ADFTD 3 类（88 人）dev-only：固定等权概率集成；无 test 评分",
           "protocol": {"features": "base = zsubj⊕mean（1 s / 256 Hz）",
                        "members": MEMBERS, "aggregation": "prob mean / log-prob mean",
                        "splits": "70/30 + LOSO(88)", "selection": "无（成员预先写死）"},
           "results": {}, "paid": {}}

    P30 = {m: np.empty((len(te), 3)) for m in MEMBERS}
    P_oof = {m: np.empty((len(y), 3)) for m in MEMBERS}
    for m in MEMBERS:
        P30[m] = proba(CONFIGS[m]().fit(X[tr], y[tr]), X[te])
        for i in range(len(y)):
            k = np.arange(len(y)) != i
            P_oof[m][i] = proba(CONFIGS[m]().fit(X[k], y[k]), X[i:i + 1])[0]
        out["results"][m] = {"7030": metrics(y[te], P30[m].argmax(axis=1)),
                             "loso": metrics(y, P_oof[m].argmax(axis=1))}
        print(f"{m:14s} 70/30 {out['results'][m]['7030']['ba']:.4f} "
              f"LOSO {out['results'][m]['loso']['ba']:.4f}", flush=True)

    for agg in ("prob_mean", "logprob_mean"):
        def combine(P):
            if agg == "prob_mean":
                return np.mean([P[m] for m in MEMBERS], axis=0)
            return np.exp(np.mean([np.log(np.clip(P[m], 1e-9, 1)) for m in MEMBERS], axis=0))
        E30 = combine(P30).argmax(axis=1)
        Eoof = combine(P_oof).argmax(axis=1)
        out["results"][f"ensemble_{agg}"] = {"7030": metrics(y[te], E30),
                                             "loso": metrics(y, Eoof)}
        out["paid"][f"ensemble_{agg}_vs_logreg_C1"] = paired_ci(y, Eoof, P_oof["logreg_C1"].argmax(axis=1))
        print(f"{agg:14s} 70/30 {out['results'][f'ensemble_{agg}']['7030']['ba']:.4f} "
              f"LOSO {out['results'][f'ensemble_{agg}']['loso']['ba']:.4f}", flush=True)

    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
