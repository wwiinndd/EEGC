#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_opt.py — BCIC-IV-2a 的 train-only 优化诊断（sub01–06，不碰 sub07–09）。

当前问题（EXP-072）：
  - nested LOSO 4 类 F 只有 .402；CSP-mu+LDA 在每个外层都被选中；
  - R 4 类先验 .253（chance .25）。
本脚本只在 **sub01–06** 上做 leave-one-subject-out CV，比较：
  - CSP-mu（1/2 comp）、CSP-mu+beta（1/2 comp）、logreg；
  - bandpower+LDA 对照；
  - EA（Euclidean alignment，逐被试无标签白化）+ CSP-mu+beta（E3）。
R：baseline vs train 内 z-score 校准的连续分数。
**sub07–09 不读取、不评估。**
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pipelines"))
from primitives import bandpass_epochs, csp_fit, csp_transform  # noqa: E402
from tools.bcic2a_rf import load, bandpower_trials, r_scores  # noqa: E402

FS = 250.0
DEV = [1, 2, 3, 4, 5, 6]


def make_clf(kind):
    if kind == "lda":
        return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


def csp_band(band, tr, te, y, comps):
    cols_tr, cols_te = [], []
    for c in range(4):
        W = csp_fit(band[tr], (y[tr] == c).astype(int), n_components=comps)
        cols_tr.append(csp_transform(band[tr], W)); cols_te.append(csp_transform(band[te], W))
    return np.concatenate(cols_tr, axis=1), np.concatenate(cols_te, axis=1)


def ea_whiten(X, subj):
    out = X.copy()
    for s in sorted(set(subj.tolist())):
        idx = np.where(subj == s)[0]
        # 每个 trial 的协方差平均（无标签）
        C = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
        for i in idx:
            z = X[i]
            C += z @ z.T / z.shape[1]
        C /= len(idx)
        C += 1e-6 * np.eye(C.shape[0])
        w, V = np.linalg.eigh(C)
        W = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-9))) @ V.T
        out[idx] = np.einsum("ck,nkt->nct", W, X[idx])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="BCIC-IV-2a train-only optimization")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    X, y, subj = load()
    m = np.isin(subj, DEV)
    X, y, subj = X[m], y[m], subj[m]
    bp = bandpower_trials(X)
    mu = bandpass_epochs(X.astype(np.float64), FS, (8.0, 13.0)).astype(np.float32)
    beta = bandpass_epochs(X.astype(np.float64), FS, (13.0, 30.0)).astype(np.float32)
    mu_ea, beta_ea = ea_whiten(mu, subj), ea_whiten(beta, subj)

    plans = ["bp110_lda", "csp_mu1", "csp_mu2", "csp_mu_beta1", "csp_mu_beta2",
             "csp_mu_beta1_logreg", "ea_csp_mu_beta1"]

    def predict(plan, tr, te):
        if plan == "bp110_lda":
            clf = make_clf("lda"); clf.fit(bp[tr].reshape(len(tr), -1), y[tr])
            return clf.predict(bp[te].reshape(len(te), -1))
        if plan.startswith("ea_csp"):
            Ftr, Fte = csp_band(mu_ea, tr, te, y, 1); Ftr2, Fte2 = csp_band(beta_ea, tr, te, y, 1)
            clf = make_clf("lda"); clf.fit(np.concatenate([Ftr, Ftr2], 1), y[tr])
            return clf.predict(np.concatenate([Fte, Fte2], 1))
        if plan == "csp_mu1":
            Ftr, Fte = csp_band(mu, tr, te, y, 1); clf = make_clf("lda")
        elif plan == "csp_mu2":
            Ftr, Fte = csp_band(mu, tr, te, y, 2); clf = make_clf("lda")
        elif plan == "csp_mu_beta1":
            Ftr, Fte = csp_band(mu, tr, te, y, 1); Ftr2, Fte2 = csp_band(beta, tr, te, y, 1)
            Ftr, Fte = np.concatenate([Ftr, Ftr2], 1), np.concatenate([Fte, Fte2], 1); clf = make_clf("lda")
        elif plan == "csp_mu_beta2":
            Ftr, Fte = csp_band(mu, tr, te, y, 2); Ftr2, Fte2 = csp_band(beta, tr, te, y, 2)
            Ftr, Fte = np.concatenate([Ftr, Ftr2], 1), np.concatenate([Fte, Fte2], 1); clf = make_clf("lda")
        elif plan == "csp_mu_beta1_logreg":
            Ftr, Fte = csp_band(mu, tr, te, y, 1); Ftr2, Fte2 = csp_band(beta, tr, te, y, 1)
            Ftr, Fte = np.concatenate([Ftr, Ftr2], 1), np.concatenate([Fte, Fte2], 1); clf = make_clf("logreg")
        else:
            raise ValueError(plan)
        clf.fit(Ftr, y[tr])
        return clf.predict(Fte)

    results = {}
    for plan in plans:
        bas = []
        for s in DEV:
            tr = np.where(subj != s)[0]; te = np.where(subj == s)[0]
            bas.append(balanced_accuracy_score(y[te], predict(plan, tr, te)))
        results[plan] = {"cv_ba": float(np.mean(bas)), "folds": [round(float(b), 4) for b in bas]}

    # R baseline vs z-score 校准
    R = r_scores(bp)
    r1 = R.argmax(axis=1)
    r2_pred = np.empty(len(y), dtype=int)
    for s in DEV:
        tr = np.where(subj != s)[0]; te = np.where(subj == s)[0]
        mu_r, sd_r = R[tr].mean(axis=0), R[tr].std(axis=0) + 1e-9
        r2_pred[te] = ((R[te] - mu_r) / sd_r).argmax(axis=1)
    out = {
        "schema": "bcic2a_opt/v1",
        "dev_subjects": DEV,
        "test_subjects": [7, 8, 9],
        "note": "只 dev sub01-06 LOSO；sub07-09 不读取/不评估",
        "F": results,
        "R": {
            "v1_ba": float(balanced_accuracy_score(y, r1)),
            "v2_zscore_ba": float(balanced_accuracy_score(y, r2_pred)),
            "v1_per_class_auc": {str(c): float(roc_auc_score((y == c).astype(int), R[:, c])) for c in range(4)},
        },
    }
    p = Path(args.out); p.mkdir(parents=True, exist_ok=True)
    (p / "bcic2a_opt.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for k, v in sorted(results.items(), key=lambda x: -x[1]["cv_ba"]):
        print(f"{k:22s} {v['cv_ba']:.4f}")
    print("R", out["R"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
