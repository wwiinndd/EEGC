#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_preproc_dev.py — TUSL 第四轮：参考/滤波/窗长（dev-only）。

背景：`tusl-repeat-2026-11-17.md` 的 dev 最好 = bp95 + 集成（logreg/LDA/SVM 概率平均）
患者级重复 CV **.6876 ± .0083**（嵌套 .6687）。本轮只动**信号层**（最像 CSBrain 协议的部分），
特征与分类器固定不变，便于归因：
  1. 参考：原始参考（基线）/ **CAR 平均参考** / **纵向双极（每对相邻 10-20 导）**；
  2. 滤波：无（基线）/ **0.1–75 Hz 带通 + 60 Hz 陷波**（CSBrain 用的是美国工频 60 Hz）；
  3. 窗长：10 s（基线，按 `.tse` 标注切）/ **5 s**（把每个 10 s 标注劈成前后两半）。
评测口径与上一轮完全一致：患者级 `StratifiedGroupKFold(5, shuffle, seed∈{0,1,2})`，
特征 = 5 频带 log bandpower（bp95），分类器 = 集成；报 mean±sd，并给"相对基线"的配对差。
**test 不参与**。用法：`.venv/bin/python tools/tusl_preproc_dev.py --out runs/<rid>/tusl_preproc.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tusl_rf import BANDS, FS, anns, edf_segments  # noqa: E402
from tusl_repeat_dev import bandpow  # noqa: E402

SEEDS = [0, 1, 2]
CH = None  # 从数据形状取


def clf(kind: str):
    if kind == "lda":
        return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(C=3.0, gamma="scale", class_weight="balanced"))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


def proba(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)
    d = m.decision_function(X)
    d = d - d.max(axis=1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(axis=1, keepdims=True)


def ens_fit_predict(Btr, ytr, Bte):
    return np.mean([proba(clf(k).fit(Btr, ytr), Bte) for k in ("logreg", "lda", "svm")], axis=0)


def apply_filt(X: np.ndarray) -> np.ndarray:
    """0.1–75 Hz 带通 + 60 Hz 陷波（TUEV/TUH 是美国数据，工频 60 Hz）。"""
    sos_bp = butter(4, [0.1, 75.0], btype="bandpass", fs=FS, output="sos")
    b, a = iirnotch(60.0, 30.0, fs=FS)
    sos_notch = tf2sos(b, a)
    Y = sosfiltfilt(sos_bp, X, axis=-1)
    return sosfiltfilt(sos_notch, Y, axis=-1)


def car(X: np.ndarray) -> np.ndarray:
    return X - X.mean(axis=1, keepdims=True)


def bipolar(X: np.ndarray) -> np.ndarray:
    """相邻导联纵向双极：0-2, 2-4, 4-6, 6-8 / 1-3, 3-5, 5-7, 7-9（成对 10-20 链）。"""
    pairs = [(0, 2), (2, 4), (4, 6), (6, 8), (1, 3), (3, 5), (5, 7), (7, 9)]
    return np.stack([X[:, a] - X[:, b] for a, b in pairs], axis=1)


def half5(X: np.ndarray):
    """把每个 10 s 段劈成前后两个 5 s 段：样本翻倍、标签/患者不变。"""
    n = X.shape[2] // 2
    return np.concatenate([X[:, :, :n], X[:, :, n:]], axis=0)


def eval_cv(Xn: np.ndarray, y: np.ndarray, pat: np.ndarray) -> dict:
    B = bandpow(Xn, BANDS).reshape(len(Xn), -1)
    seeds, kappas = [], []
    for seed in SEEDS:
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.empty(len(y), dtype=int)
        for tr, te in sgk.split(B, y, pat):
            pred[te] = ens_fit_predict(B[tr], y[tr], B[te]).argmax(1)
        seeds.append(float(balanced_accuracy_score(y, pred)))
        kappas.append(float(cohen_kappa_score(y, pred)))
    return {"n_segments": int(len(y)), "ba_seeds": seeds,
            "ba_mean": float(np.mean(seeds)), "ba_sd": float(np.std(seeds, ddof=1)),
            "kappa_mean": float(np.mean(kappas))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    X0, y0, pat0 = edf_segments(anns())
    print(f"raw {X0.shape} y {np.bincount(y0)}", flush=True)
    out = {"schema": "tusl_preproc_dev/v1",
           "scope": "TUSL 3 类 dev-only；患者级重复 CV（5 折 × 3 seed）；固定集成；test 不参与",
           "protocol": {"cv": "StratifiedGroupKFold(5, shuffle, seed)", "seeds": SEEDS,
                        "features": "5 频带 log bandpower（bp95）",
                        "classifier": "集成 = mean(prob logreg, LDA, SVM-RBF)"},
           "results": {}, "paired": {}}
    variants = {
        "raw_10s": lambda: X0,
        "car_10s": lambda: car(X0),
        "bip_10s": lambda: bipolar(X0),
        "filt_10s": lambda: apply_filt(X0),
        "car+filt_10s": lambda: apply_filt(car(X0)),
        "raw_5s": lambda: half5(X0),
        "car_5s": lambda: half5(car(X0)),
        "car+filt_5s": lambda: half5(apply_filt(car(X0))),
    }
    base = None
    for name, fn in variants.items():
        Xn = fn()
        if Xn.shape[0] != len(y0):     # half5 让样本翻倍
            y = np.concatenate([y0, y0]); pat = np.concatenate([pat0, pat0])
        else:
            y, pat = y0, pat0
        r = eval_cv(Xn, y, pat)
        out["results"][name] = r
        if name == "raw_10s":
            base = r
        print(f"{name:15s} n={r['n_segments']:4d} BA {r['ba_mean']:.4f} ± {r['ba_sd']:.4f}",
              flush=True)
    for name, r in out["results"].items():
        out["paired"][name] = {
            "delta": float(r["ba_mean"] - base["ba_mean"]),
            "n_seeds_positive": int(sum(1 for a, b in zip(r["ba_seeds"], base["ba_seeds"]) if a > b))}
    best = max(out["results"].items(), key=lambda kv: kv[1]["ba_mean"])
    out["baseline"] = {"config": "raw_10s", **base}
    out["best"] = {"config": best[0], **best[1], "paired_vs_baseline": out["paired"][best[0]]}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("best", best[0], round(best[1]["ba_mean"], 4), out["paired"][best[0]], flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
