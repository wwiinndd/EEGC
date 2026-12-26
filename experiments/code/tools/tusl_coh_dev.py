#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_coh_dev.py — TUSL 第六轮：双极间的空间耦合特征（协方差/相干性）（dev-only）。

背景：`tusl-bipolar-2026-11-17.md` 的 dev 最好 = 纵向双极(8 对) + 5 带 bandpower + SVM(C=3)：
段级 .7438 ± .0136，嵌套 .7234 ± .0287。bandpower 只看单通道功率，不看**通道间耦合**。
本轮在同一 10 s 窗、同一 8 双极通道上加两类耦合特征：
  - `coh`：每频带内 28 对双极的 magnitude-squared coherence（5×28 = 140 维）；
  - `cov`：全带 8×8 协方差 → 对角收缩 → 矩阵对数 → 上三角 36 维。
评测与上一轮同口径：患者级 `StratifiedGroupKFold(5, shuffle, seed∈0..4)`；
候选 = {bp, bp+coh, bp+cov, bp+coh+cov} × {SVM(C=3), 集成}；另做嵌套 CV（内层 3 折选）。
**test 不参与**。用法：`.venv/bin/python tools/tusl_coh_dev.py --out runs/<rid>/tusl_coh.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import logm
from scipy.signal import csd, welch
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tusl_rf import BANDS, FS, anns, edf_segments  # noqa: E402
from tusl_repeat_dev import bandpow  # noqa: E402
from tusl_nested_dev import clf, proba  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
INNER = 3
CLASSES = ["bckg", "slow", "seiz"]
PAIRS = [(0, 2), (2, 4), (4, 6), (6, 8), (1, 3), (3, 5), (5, 7), (7, 9)]
NPER = 512


def bipolar(X: np.ndarray) -> np.ndarray:
    return np.stack([X[:, a] - X[:, b] for a, b in PAIRS], axis=1)


def coh_feats(B: np.ndarray) -> np.ndarray:
    """B: (n,8,T) → (n, 5 带 × 28 对) 分频带平均幅值平方相干。"""
    n, ch, _ = B.shape
    pairs = [(i, j) for i in range(ch) for j in range(i + 1, ch)]
    out = np.zeros((n, len(BANDS) * len(pairs)), dtype=np.float32)
    for k in range(n):
        f, p_ii = welch(B[k], fs=FS, nperseg=NPER, noverlap=NPER // 2, axis=-1)
        for pi, (i, j) in enumerate(pairs):
            _, p_ij = csd(B[k][i], B[k][j], fs=FS, nperseg=NPER, noverlap=NPER // 2)
            coh = (np.abs(p_ij) ** 2) / (p_ii[i] * p_ii[j] + 1e-20)
            for b, (lo, hi) in enumerate(BANDS):
                m = (f >= lo) & (f < hi)
                out[k, b * len(pairs) + pi] = float(coh[m].mean())
    return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)


def cov_feats(B: np.ndarray) -> np.ndarray:
    """B: (n,8,T) → 全带协方差 → 收缩 → logm → 上三角 36 维。"""
    n, ch, _ = B.shape
    tri = np.triu_indices(ch)
    out = np.zeros((n, len(tri[0])), dtype=np.float32)
    for k in range(n):
        C = np.cov(B[k])
        C = (1 - 0.1) * C + 0.1 * np.diag(np.diag(C)) + 1e-6 * np.trace(C) / ch * np.eye(ch)
        L = np.real(logm(C))
        out[k] = L[tri]
    return np.nan_to_num(out)


def ens_proba(Btr, ytr, Bte):
    return np.mean([proba(clf(k, 3.0).fit(Btr, ytr), Bte)
                    for k in ("logreg", "lda", "svm")], axis=0)


def fit_pred(kind, Btr, ytr, Bte):
    if kind == "ens":
        return ens_proba(Btr, ytr, Bte).argmax(1)
    return clf(kind, 3.0).fit(Btr, ytr).predict(Bte)


def eval_fixed(B, y, pat, kind, seeds=SEEDS) -> dict:
    bas, kaps, recs = [], [], []
    for seed in seeds:
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.empty(len(y), dtype=int)
        for tr, te in sgk.split(B, y, pat):
            pred[te] = fit_pred(kind, B[tr], y[tr], B[te])
        bas.append(float(balanced_accuracy_score(y, pred)))
        kaps.append(float(cohen_kappa_score(y, pred)))
        recs.append(recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0))
    return {"ba_seeds": bas, "ba_mean": float(np.mean(bas)),
            "ba_sd": float(np.std(bas, ddof=1)), "kappa_mean": float(np.mean(kaps)),
            "recall_mean": {CLASSES[i]: float(np.mean([r[i] for r in recs])) for i in range(3)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    X, y, pat = edf_segments(anns())
    B = bipolar(X)
    print(f"bipolar {B.shape}", flush=True)
    bp = bandpow(B, BANDS).reshape(len(B), -1)
    coh = coh_feats(B)
    print(f"coh {coh.shape}", flush=True)
    cv = cov_feats(B)
    print(f"cov {cv.shape}", flush=True)
    feats = {"bp": bp, "bp+coh": np.concatenate([bp, coh], axis=1),
             "bp+cov": np.concatenate([bp, cv], axis=1),
             "bp+coh+cov": np.concatenate([bp, coh, cv], axis=1)}
    out = {"schema": "tusl_coh_dev/v1",
           "scope": "TUSL 3 类 dev-only；双极 bandpower + 相干/协方差；患者级重复 CV + 嵌套；test 不参与",
           "protocol": {"cv": "StratifiedGroupKFold(5, shuffle, seed∈0..4)",
                        "features": {"bp": "8 双极 × 5 带 log bandpower（40）",
                                     "coh": "28 对 × 5 带幅值平方相干（140）",
                                     "cov": "全带 8×8 协方差 → 收缩 → logm → 上三角（36）"},
                        "inner": f"{INNER} 折"}, "results": {}, "nested": {}}
    cands = [(f, k) for f in feats for k in ("svm", "ens")]
    for f, k in cands:
        r = eval_fixed(feats[f], y, pat, k)
        out["results"][f"{f}|{k}"] = r
        print(f"{f:12s} {k:4s} BA {r['ba_mean']:.4f} ± {r['ba_sd']:.4f}", flush=True)
    base = out["results"]["bp|svm"]
    out["paired_vs_bp_svm"] = {k: {"delta": v["ba_mean"] - base["ba_mean"],
                                   "n_seeds_positive": int(sum(
                                       1 for a, b in zip(v["ba_seeds"], base["ba_seeds"]) if a > b))}
                               for k, v in out["results"].items()}
    nested, chosen = [], []
    for seed in range(3):
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pred = np.empty(len(y), dtype=int)
        for tr, te in sgk.split(feats["bp"], y, pat):
            isgk = StratifiedGroupKFold(n_splits=INNER, shuffle=True, random_state=100 + seed)
            scores = {}
            for (f, k) in cands:
                Bi = feats[f][tr]
                p = np.empty(len(tr), dtype=int)
                for itr, ite in isgk.split(Bi, y[tr], groups=pat[tr]):
                    p[ite] = fit_pred(k, Bi[itr], y[tr][itr], Bi[ite])
                scores[(f, k)] = float(balanced_accuracy_score(y[tr], p))
            best = max(scores.items(), key=lambda kv: kv[1])[0]
            chosen.append(f"{best[0]}|{best[1]}")
            pred[te] = fit_pred(best[1], feats[best[0]][tr], y[tr], feats[best[0]][te])
        nested.append({"seed": seed, "ba": float(balanced_accuracy_score(y, pred)),
                       "kappa": float(cohen_kappa_score(y, pred)),
                       "recall": {CLASSES[i]: float(v) for i, v in enumerate(
                           recall_score(y, pred, labels=[0, 1, 2], average=None,
                                        zero_division=0))}})
        print(f"nested seed {seed}: {nested[-1]['ba']:.4f}", flush=True)
    out["nested"] = {"runs": nested,
                     "ba_mean": float(np.mean([r["ba"] for r in nested])),
                     "ba_sd": float(np.std([r["ba"] for r in nested], ddof=1)),
                     "chosen": chosen}
    best = max(out["results"].items(), key=lambda kv: kv[1]["ba_mean"])
    out["best"] = {"config": best[0], **best[1],
                   "paired_vs_bp_svm": out["paired_vs_bp_svm"][best[0]]}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("best", best[0], round(best[1]["ba_mean"], 4), flush=True)
    print("nested", round(out["nested"]["ba_mean"], 4), "±", round(out["nested"]["ba_sd"], 4),
          flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
