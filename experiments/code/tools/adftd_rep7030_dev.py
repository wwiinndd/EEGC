#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_rep7030_dev.py — 重复 70/30 划分下两个集成的稳健性（dev-only）。

单一确定性 70/30（61/27）只有 27 个测试被试，CI 很宽。本脚本用 **20 次分层随机 70/30**
（被试级，seed 固定）重跑固定成员，报告均值±sd 与"集成优于 raw baselogreg"的胜率，
用来看 §7 的集成增益是否依赖某一次切分。**test 不参与**。
用法：`.venv/bin/python tools/adftd_rep7030_dev.py --raw <feats.npz> --deriv <deriv_feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))


def lr():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=1.0))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--deriv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-splits", type=int, default=20)
    args = ap.parse_args(argv)
    t0 = time.time()
    R = np.load(args.raw)
    D = np.load(args.deriv)
    y = R["y"]
    rawX = np.concatenate([R["zsubj"], R["mean"]], axis=1)
    dvX = D["zsubj"]
    members = {
        "logreg_raw": (rawX, lr),
        "logreg_deriv": (dvX, lr),
        "kbest30_raw": (rawX, lambda: make_pipeline(StandardScaler(), SelectKBest(f_classif, k=30),
                                                    LogisticRegression(max_iter=500, tol=1e-3,
                                                                       class_weight="balanced", C=1.0))),
        "pca40_raw": (rawX, lambda: make_pipeline(StandardScaler(), PCA(n_components=40, random_state=0),
                                                  LogisticRegression(max_iter=500, tol=1e-3,
                                                                     class_weight="balanced", C=1.0))),
    }
    sss = StratifiedShuffleSplit(n_splits=args.n_splits, test_size=0.3, random_state=0)
    rows = []
    for k, (tr, te) in enumerate(sss.split(rawX, y)):
        P = {}
        for name, (X, mk) in members.items():
            P[name] = mk().fit(X[tr], y[tr]).predict_proba(X[te])
        E = np.mean([P[m] for m in ("logreg_raw", "logreg_deriv", "kbest30_raw", "pca40_raw")],
                    axis=0).argmax(axis=1)
        er = np.mean([P[m] for m in ("logreg_raw", "kbest30_raw", "pca40_raw")], axis=0).argmax(axis=1)
        rows.append({"split": k,
                     "logreg_raw": float(balanced_accuracy_score(y[te], P["logreg_raw"].argmax(axis=1))),
                     "logreg_deriv": float(balanced_accuracy_score(y[te], P["logreg_deriv"].argmax(axis=1))),
                     "ensemble_cross": float(balanced_accuracy_score(y[te], E)),
                     "ensemble_raw": float(balanced_accuracy_score(y[te], er))})
        print(f"split {k:02d} raw {rows[-1]['logreg_raw']:.3f} cross {rows[-1]['ensemble_cross']:.3f}",
              flush=True)
    arr = {key: np.array([r[key] for r in rows]) for key in rows[0] if key != "split"}
    summary = {key: {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                     "min": float(v.min()), "max": float(v.max())} for key, v in arr.items()}
    summary["paired"] = {
        "ensemble_cross_minus_logreg_raw": {
            "mean": float((arr["ensemble_cross"] - arr["logreg_raw"]).mean()),
            "sd": float((arr["ensemble_cross"] - arr["logreg_raw"]).std(ddof=1)),
            "wins": int((arr["ensemble_cross"] > arr["logreg_raw"]).sum()),
            "n": len(rows)},
        "ensemble_raw_minus_logreg_raw": {
            "mean": float((arr["ensemble_raw"] - arr["logreg_raw"]).mean()),
            "sd": float((arr["ensemble_raw"] - arr["logreg_raw"]).std(ddof=1)),
            "wins": int((arr["ensemble_raw"] > arr["logreg_raw"]).sum()),
            "n": len(rows)},
    }
    out = {"schema": "adftd_rep7030_dev/v1",
           "scope": "ADFTD 3 类 dev-only：20 次分层随机 70/30 的稳健性；无 test 评分",
           "protocol": {"split": f"StratifiedShuffleSplit(n_splits={args.n_splits}, test_size=0.3, "
                                 "random_state=0)，被试级",
                        "members": list(members), "clf": "logreg(max_iter=500, tol=1e-3)"},
           "summary": summary, "rows": rows, "elapsed_s": round(time.time() - t0, 1)}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
