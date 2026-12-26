#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuab_rf.py — TUAB 上的 R（临床先验规则）与 F（冻结 plan 选择）两臂。

前置：`tools/tuab_baseline.py --cache ... --cache-only` 生成的 `features.npz`
（逐窗 115 维 = 23 导 × 5 频带 Welch log power；band-major 顺序）。

知识来源（见 notes/tuab-knowledge-2026-11-12.md）：
  异常 EEG 的临床先验主要是 **慢化**（delta/theta 增多）、**alpha 衰减**、
  **左右不对称/局灶性慢波**；beta 增多可提示药物影响但特异性低。
  这些先验既用于 R 的规则，也用于约束 F 的 plan space（慢化/alpha/不对称特征）。

R（rule_library）：
  4 条规则，阈值只从 **train** 的分位数取：
    r1 slow  = mean(rel delta,theta) > q75(train)
    r2 alpha = mean(rel alpha)      < q25(train)
    r3 slow_asym  = max 同源导 |Δ|（delta/theta 均值）> q75
    r4 alpha_asym = max 同源导 |Δ|（alpha）> q75
  score = 4 条投票的均值；阈值 k 在 train 内按病人分组 CV 校准（bounded calibration）。
  不看 eval 标签。

F（frozen_primitives，只选不写）：
  plan space = 特征族 × 分类器；用 train 内按病人分组 5 折选 plan（recording 级 BA），
  选完在 train 全量重训，eval 只跑一次。

用法：
  .venv-analysis/bin/python tools/tuab_rf.py \
      --cache runs/exp064-tuab-rf-20261112-2040/features.npz \
      --out runs/exp064-tuab-rf-20261112-2040
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CH = [
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8",
    "T3", "T4", "T5", "T6", "A1", "A2", "FZ", "CZ", "PZ", "T1", "T2",
]
BAND = ["delta", "theta", "alpha", "beta", "gamma"]
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15)]  # 同源导


def patient_of(path: str) -> str:
    m = re.match(r"([a-z]+)_s\d+_t\d+", Path(path).stem)
    return m.group(1) if m else Path(path).stem


def build_features(X: np.ndarray) -> dict[str, np.ndarray]:
    bp = X.reshape(-1, len(BAND), len(CH))  # (n,5,23)
    rel = bp - bp.mean(axis=1, keepdims=True)
    band_mean = bp.mean(axis=2)
    left = [l for l, _ in PAIRS]
    right = [r for _, r in PAIRS]
    asym = np.abs(bp[:, :, left] - bp[:, :, right]).max(axis=2)  # (n,5)
    slow = rel[:, 0:2, :].mean(axis=(1, 2))
    alpha = rel[:, 2, :].mean(axis=1)
    beta = rel[:, 3, :].mean(axis=1)
    slow_asym = asym[:, 0:2].mean(axis=1)
    alpha_asym = asym[:, 2]
    rules = np.stack([slow, alpha, beta, slow_asym, alpha_asym], axis=1)
    return {
        "bp115": X,
        "rel115": rel.reshape(len(X), -1),
        "bp5": band_mean,
        "bp5_rules": np.concatenate([band_mean, rules], axis=1),
        "bp115_rules": np.concatenate([X, rules], axis=1),
        "bp115_asym": np.concatenate([X, asym], axis=1),
        "rule_features": rules,
        "slow": slow, "alpha": alpha, "beta": beta,
        "slow_asym": slow_asym, "alpha_asym": alpha_asym,
    }


def rec_ba(recs, y, prob):
    by = {}
    for r, t, p in zip(recs, y, prob):
        by.setdefault(r, []).append((t, p))
    yt, yp, pp = [], [], []
    for r, rows in by.items():
        t = rows[0][0]
        p = float(np.mean([x[1] for x in rows]))
        yt.append(int(t)); pp.append(p); yp.append(int(p >= 0.5))
    return {
        "ba": float(balanced_accuracy_score(yt, yp)),
        "auc": float(roc_auc_score(yt, pp)),
        "recall_normal": float(recall_score(yt, yp, pos_label=0)),
        "recall_abnormal": float(recall_score(yt, yp, pos_label=1)),
        "n_recordings": len(yt),
    }


def run_rules(f: dict, ytr, rtr, yte, rte) -> dict:
    tr_slow, tr_alpha = f["slow"], f["alpha"]
    tr_slow_asym, tr_alpha_asym = f["slow_asym"], f["alpha_asym"]
    q = lambda a, x: float(np.quantile(a, x))
    thr = {
        "slow_q75": q(tr_slow[: len(ytr)], 0.75),
        "alpha_q25": q(tr_alpha[: len(ytr)], 0.25),
        "slow_asym_q75": q(tr_slow_asym[: len(ytr)], 0.75),
        "alpha_asym_q75": q(tr_alpha_asym[: len(ytr)], 0.75),
    }

    def votes(feats):
        v = (
            (feats["slow"] > thr["slow_q75"]).astype(int)
            + (feats["alpha"] < thr["alpha_q25"]).astype(int)
            + (feats["slow_asym"] > thr["slow_asym_q75"]).astype(int)
            + (feats["alpha_asym"] > thr["alpha_asym_q75"]).astype(int)
        )
        return v / 4.0

    vtr = votes({k: f[k][: len(ytr)] for k in ("slow", "alpha", "slow_asym", "alpha_asym")})
    vte = votes({k: f[k][len(ytr):] for k in ("slow", "alpha", "slow_asym", "alpha_asym")})

    # 在 train 内按病人分组 CV 校准 vote 阈值（只看 train）
    groups = np.array([patient_of(p) for p in rtr])
    gkf = GroupKFold(n_splits=5)
    best = None
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        scores = []
        for tr_idx, va_idx in gkf.split(vtr, ytr, groups):
            # 每折用 train 折重新算分位阈值，避免用验证折
            qf = {
                "slow_q75": q(f["slow"][tr_idx], 0.75),
                "alpha_q25": q(f["alpha"][tr_idx], 0.25),
                "slow_asym_q75": q(f["slow_asym"][tr_idx], 0.75),
                "alpha_asym_q75": q(f["alpha_asym"][tr_idx], 0.75),
            }
            vv = (
                (f["slow"][va_idx] > qf["slow_q75"]).astype(int)
                + (f["alpha"][va_idx] < qf["alpha_q25"]).astype(int)
                + (f["slow_asym"][va_idx] > qf["slow_asym_q75"]).astype(int)
                + (f["alpha_asym"][va_idx] > qf["alpha_asym_q75"]).astype(int)
            ) / 4.0
            scores.append(rec_ba(rtr[va_idx], ytr[va_idx], (vv >= t).astype(float))["ba"])
        mean_ba = float(np.mean(scores))
        if best is None or mean_ba > best[1]:
            best = (t, mean_ba)
    thr_vote, cv_ba = best
    pred = (vte >= thr_vote).astype(int)

    # 单规则 AUC（window 级，eval；只作诊断）
    single = {}
    for name, arr, sign in (("slow", f["slow"], 1), ("alpha", f["alpha"], -1),
                            ("slow_asym", f["slow_asym"], 1), ("alpha_asym", f["alpha_asym"], 1)):
        val = arr[len(ytr):] * sign
        single[name] = float(roc_auc_score(yte, val))

    return {
        "thresholds_train": thr,
        "vote_threshold": thr_vote,
        "cv_ba_train": cv_ba,
        "eval": rec_ba(rte, yte, pred.astype(float)),
        "single_rule_auc_eval": single,
        "note": "R：4 条临床先验规则 + train 内 CV 校准 vote 阈值；评分见 §5",
    }


def make_clf(name: str):
    if name == "lda":
        return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


PLANS = [
    ("bp115_logreg", "bp115", "logreg"),
    ("bp115_lda", "bp115", "lda"),
    ("rel115_logreg", "rel115", "logreg"),
    ("bp5_logreg", "bp5", "logreg"),
    ("bp5_rules_logreg", "bp5_rules", "logreg"),
    ("bp115_rules_logreg", "bp115_rules", "logreg"),
    ("bp115_asym_logreg", "bp115_asym", "logreg"),
    ("bp115_rules_lda", "bp115_rules", "lda"),
    ("rules_logreg", "rule_features", "logreg"),
]


def run_f(f: dict, ytr, rtr, yte, rte) -> dict:
    groups = np.array([patient_of(p) for p in rtr])
    gkf = GroupKFold(n_splits=5)
    rows = []
    for pid, fkey, clf_name in PLANS:
        Xtr = f[fkey][: len(ytr)]
        scores = []
        for tr_idx, va_idx in gkf.split(Xtr, ytr, groups):
            clf = make_clf(clf_name)
            clf.fit(Xtr[tr_idx], ytr[tr_idx])
            prob = clf.predict_proba(Xtr[va_idx])[:, 1]
            scores.append(rec_ba(rtr[va_idx], ytr[va_idx], prob)["ba"])
        rows.append({"plan": pid, "features": fkey, "clf": clf_name,
                     "cv_ba_mean": float(np.mean(scores)), "cv_ba_folds": [float(x) for x in scores]})
    best = max(rows, key=lambda r: r["cv_ba_mean"])
    Xtr = f[best["features"]][: len(ytr)]
    Xte = f[best["features"]][len(ytr):]
    clf = make_clf(best["clf"])
    clf.fit(Xtr, ytr)
    prob = clf.predict_proba(Xte)[:, 1]
    return {
        "plans": rows,
        "selected": best,
        "eval": rec_ba(rte, yte, prob),
        "note": "F：plan 选择只在 train 内按病人分组 5 折；eval 只跑 selected 一次",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="TUAB R/F 两臂")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    z = np.load(args.cache)
    Xtr, ytr, rtr = z["Xtr"].astype(np.float64), z["ytr"], z["rtr"]
    Xte, yte, rte = z["Xte"].astype(np.float64), z["yte"], z["rte"]
    f = build_features(np.concatenate([Xtr, Xte]))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res = {
        "schema": "tuab_rf/v1",
        "data": {"n_train_windows": int(len(ytr)), "n_eval_windows": int(len(yte))},
        "R": run_rules(f, ytr, rtr, yte, rte),
        "F": run_f(f, ytr, rtr, yte, rte),
    }
    (out / "tuab_rf.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("R eval", res["R"]["eval"], "cv", round(res["R"]["cv_ba_train"], 4), "vote_thr", res["R"]["vote_threshold"])
    print("F selected", res["F"]["selected"]["plan"], "cv", round(res["F"]["selected"]["cv_ba_mean"], 4), "eval", res["F"]["eval"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
