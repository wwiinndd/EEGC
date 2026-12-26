#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuab_trainopt.py — TUAB 只用 train 的 plan 搜索（不碰 eval）。

前置：`runs/exp064-tuab-rf-20261112-2040/features.npz`（逐窗 115 维 bandpower）。
只使用 train（病人分组 5 折）选择 plan；**不读取 eval 标签/预测**。

特征族（都从 115 维 bandpower 派生）：
  bp115        23 导 × 5 频带 log power
  rel115       每导 5 频带 log ratio
  bp5          5 频带导均值
  bp5_rules    bp5 + 5 个知识特征
  bp115_rules  bp115 + 5 个知识特征
  bp115_asym   bp115 + 5 频带同源不对称
  stats        每频带跨导 mean/std/min/max + spectral slope + 规则特征
  ratios       每导频带比（theta/alpha、delta/alpha、(δ+θ)/(α+β)、β/α）的 mean/std + 不对称

聚合：mean / max / top3 / top5（recording 级概率）。
分类器：logreg(C=1/0.1, balanced) / LDA(shrinkage)。

用法：
  .venv-analysis/bin/python tools/tuab_trainopt.py \
    --cache runs/exp064-tuab-rf-20261112-2040/features.npz \
    --out runs/exp067-tuab-trainopt-20261112-2130
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.tuab_rf import patient_of  # noqa: E402

CH_N = 23
BAND_N = 5
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15)]
CENTERS = np.log10([2.5, 6.0, 10.5, 21.5, 37.5])


def agg_prob(recs, prob, how: str):
    by = {}
    for r, p in zip(recs, prob):
        by.setdefault(r, []).append(float(p))
    out = []
    for r, v in by.items():
        v = np.sort(np.asarray(v))[::-1]
        if how == "mean":
            x = v.mean()
        elif how == "max":
            x = v[0]
        elif how == "top3":
            x = v[:3].mean()
        elif how == "top5":
            x = v[:5].mean()
        else:
            raise ValueError(how)
        out.append((r, float(x)))
    return out


def rec_metrics(recs, y, prob):
    by = {}
    for r, t, p in zip(recs, y, prob):
        by.setdefault(r, []).append((int(t), float(p)))
    yt, pp = [], []
    for r, rows in by.items():
        yt.append(rows[0][0])
        pp.append(float(np.mean([x[1] for x in rows])))
    yp = [int(p >= 0.5) for p in pp]
    return {
        "ba": float(balanced_accuracy_score(yt, yp)),
        "auc": float(roc_auc_score(yt, pp)) if len(set(yt)) == 2 else None,
        "n_recordings": len(yt),
    }


def build_bank(X: np.ndarray) -> dict[str, np.ndarray]:
    bp = X.reshape(-1, BAND_N, CH_N)
    rel = bp - bp.mean(axis=1, keepdims=True)
    band_mean = bp.mean(axis=2)
    left = [l for l, _ in PAIRS]
    right = [r for _, r in PAIRS]
    asym = np.abs(bp[:, :, left] - bp[:, :, right]).max(axis=2)
    slow = rel[:, 0:2, :].mean(axis=(1, 2))
    alpha = rel[:, 2, :].mean(axis=1)
    beta = rel[:, 3, :].mean(axis=1)
    slow_asym = asym[:, 0:2].mean(axis=1)
    alpha_asym = asym[:, 2]
    rules = np.stack([slow, alpha, beta, slow_asym, alpha_asym], axis=1)

    # 跨导统计 + 每导 spectral slope
    ch_stats = np.concatenate([bp.mean(axis=2), bp.std(axis=2), bp.min(axis=2), bp.max(axis=2)], axis=1)
    slope = np.polyfit(CENTERS, bp.transpose(0, 2, 1).reshape(-1, BAND_N).T, 1)[0]
    slope = slope.reshape(-1, CH_N) if slope.size == CH_N * len(X) else None
    if slope is None:
        slope_feats = np.zeros((len(X), 2))
    else:
        slope_feats = np.stack([slope.mean(axis=1), slope.std(axis=1)], axis=1)
    stats = np.concatenate([ch_stats, slope_feats, rules], axis=1)

    # 频带比：log 差
    eps = 1e-6
    ratios = []
    for a, b in [(1, 2), (0, 2), (0, 1), (3, 2)]:
        ratios.append(bp[:, a, :] - bp[:, b, :])
    ratios = np.stack(ratios, axis=1)  # (n,4,23)
    ratios = np.concatenate([ratios.mean(axis=2), ratios.std(axis=2), asym], axis=1)

    return {
        "bp115": X,
        "rel115": rel.reshape(len(X), -1),
        "bp5": band_mean,
        "bp5_rules": np.concatenate([band_mean, rules], axis=1),
        "bp115_rules": np.concatenate([X, rules], axis=1),
        "bp115_asym": np.concatenate([X, asym], axis=1),
        "stats": stats,
        "ratios": ratios,
        "stats_ratios": np.concatenate([stats, ratios], axis=1),
    }


def make_clf(kind: str):
    if kind == "lda":
        return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    if kind == "logreg01":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=0.1))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


PLANS = []
for feat in ("bp115", "rel115", "bp5", "bp5_rules", "bp115_rules", "bp115_asym", "stats", "ratios", "stats_ratios"):
    for clf in ("logreg", "lda"):
        PLANS.append((f"{feat}_{clf}", feat, clf))
for feat in ("bp115", "stats_ratios"):
    PLANS.append((f"{feat}_logreg01", feat, "logreg01"))

AGGS = ("mean", "max", "top3", "top5")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TUAB train-only plan search")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    z = np.load(args.cache)
    Xtr, ytr, rtr = z["Xtr"].astype(np.float64), z["ytr"], z["rtr"]
    bank = build_bank(Xtr)
    groups = np.array([patient_of(p) for p in rtr])
    gkf = GroupKFold(n_splits=5)
    rows = []
    for pid, fkey, clf_name in PLANS:
        X = bank[fkey]
        agg_scores = {a: {"ba": [], "auc": []} for a in AGGS}
        for tr, va in gkf.split(X, ytr, groups):
            clf = make_clf(clf_name)
            clf.fit(X[tr], ytr[tr])
            prob = clf.predict_proba(X[va])[:, 1]
            for a in AGGS:
                items = agg_prob(rtr[va], prob, a)
                rr = [x[0] for x in items]
                pp = [x[1] for x in items]
                # 每 recording 的真值
                ymap = {}
                for r, y in zip(rtr[va], ytr[va]):
                    ymap[r] = int(y)
                yt = [ymap[r] for r in rr]
                yp = [int(p >= 0.5) for p in pp]
                agg_scores[a]["ba"].append(float(balanced_accuracy_score(yt, yp)))
                if len(set(yt)) == 2:
                    agg_scores[a]["auc"].append(float(roc_auc_score(yt, pp)))
        for a in AGGS:
            rows.append({
                "plan": pid, "features": fkey, "clf": clf_name, "agg": a,
                "cv_ba_mean": float(np.mean(agg_scores[a]["ba"])),
                "cv_ba_folds": [round(x, 4) for x in agg_scores[a]["ba"]],
                "cv_auc_mean": float(np.mean(agg_scores[a]["auc"])) if agg_scores[a]["auc"] else None,
            })
    rows.sort(key=lambda r: r["cv_ba_mean"], reverse=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "tuab_trainopt/v1",
        "data": {"n_train_windows": int(len(ytr)), "n_train_recordings": int(len(set(rtr)))},
        "selection": "only train, patient-grouped 5-fold CV; eval not read",
        "top": rows[:20],
        "all": rows,
    }
    (out / "tuab_trainopt.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for r in rows[:10]:
        print(f"{r['plan']:24s} {r['agg']:5s} CV BA {r['cv_ba_mean']:.4f} AUC {r['cv_auc_mean']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
