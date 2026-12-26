#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_ens2_dev.py — ADFTD 跨数据源固定集成（dev-only）。

动机：`adftd_ens_dev.py` 的 raw 特征固定集成 LOSO .6878（Δ +.028，CI 跨 0）；
`adftd_deriv2_dev.py` 的 deriv zsubj LOSO .6828（F 召回 .478→.609，70/30 更低）。
本轮把两件**已在 dev 上观察到的方向**合成一个**无选型的固定等权集成**：
  - logreg(raw base)、logreg(deriv zsubj)、kbest30(raw base)、pca40(raw base)；
  - 概率算术平均；70/30 + LOSO(88) + 逐类 recall + 配对 bootstrap vs raw base logreg。
这是探索性组合（成员来自本轮 dev 观察），结论只作方向，登记为 dev/exploratory。
**test 不参与**。用法：`.venv/bin/python tools/adftd_ens2_dev.py --raw <feats.npz> --deriv <deriv_feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, split_7030  # noqa: E402
from adftd_rf import subjects  # noqa: E402


def proba(m, X):
    return m.predict_proba(X)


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


def member_specs():
    return {
        "logreg_raw": ("raw", lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))),
        "logreg_deriv": ("deriv", lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))),
        "kbest30_raw": ("raw", lambda: make_pipeline(
            StandardScaler(), SelectKBest(f_classif, k=30),
            LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))),
        "pca40_raw": ("raw", lambda: make_pipeline(
            StandardScaler(), PCA(n_components=40, random_state=0),
            LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))),
    }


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
    assert np.array_equal(y, D["y"])
    rawX = np.concatenate([R["zsubj"], R["mean"]], axis=1)
    dvX = D["zsubj"]
    tr, te = split_7030(subjects())
    tr, te = np.array(tr), np.array(te)
    specs = member_specs()
    out = {"schema": "adftd_ens2_dev/v1",
           "scope": "ADFTD 3 类 dev-only：raw/deriv 跨源固定等权集成（探索性）；无 test 评分",
           "protocol": {"members": list(specs), "aggregation": "prob mean",
                        "splits": "70/30 + LOSO(88)", "note": "成员来自本轮 dev 观察，属探索性组合"},
           "results": {}, "paid": {}}
    P30, Poof = {}, {}
    for name, (src, mk) in specs.items():
        X = rawX if src == "raw" else dvX
        P30[name] = proba(mk().fit(X[tr], y[tr]), X[te])
        Poof[name] = np.empty((len(y), 3))
        for i in range(len(y)):
            m = np.arange(len(y)) != i
            Poof[name][i] = proba(mk().fit(X[m], y[m]), X[i:i + 1])[0]
        out["results"][name] = {"7030": metrics(y[te], P30[name].argmax(axis=1)),
                                "loso": metrics(y, Poof[name].argmax(axis=1))}
        print(f"{name:14s} 70/30 {out['results'][name]['7030']['ba']:.4f} "
              f"LOSO {out['results'][name]['loso']['ba']:.4f}", flush=True)
    E30 = np.mean(list(P30.values()), axis=0).argmax(axis=1)
    Eoof = np.mean(list(Poof.values()), axis=0).argmax(axis=1)
    out["results"]["ensemble"] = {"7030": metrics(y[te], E30), "loso": metrics(y, Eoof)}
    base_oof = Poof["logreg_raw"].argmax(axis=1)
    out["paid"]["ensemble_vs_logreg_raw"] = paired_ci(y, Eoof, base_oof)
    print("ensemble 70/30 %.4f LOSO %.4f" % (out["results"]["ensemble"]["7030"]["ba"],
                                             out["results"]["ensemble"]["loso"]["ba"]),
          out["results"]["ensemble"]["loso"]["per_class_recall"], flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
