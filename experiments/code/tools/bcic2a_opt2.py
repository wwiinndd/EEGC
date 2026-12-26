#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_opt2.py — BCIC-IV-2a 继续优化（dev sub01–06，test 7–9 不读）。

在 EXP-073 的 EA + CSP-mu+beta（.4580）基础上继续比较：
  - EA + CSP 2 comps / logreg / wide(8–30)；
  - EA + covariance tangent-space + LDA；
  - EA + bandpower + LDA。
指标：BA、Cohen's Kappa、Weighted F1（对齐 Uni-NTFM 的三个报告指标）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "pipelines"))
from primitives import bandpass_epochs, csp_fit, csp_transform  # noqa: E402
from tools.bcic2a_rf import load, bandpower_trials  # noqa: E402
from tools.bcic2a_opt import ea_whiten  # noqa: E402

FS = 250.0
DEV = [1, 2, 3, 4, 5, 6]


def make_clf(kind):
    if kind == "lda":
        return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


def csp_band(band, tr, te, y, comps):
    a, b = [], []
    for c in range(4):
        W = csp_fit(band[tr], (y[tr] == c).astype(int), n_components=comps)
        a.append(csp_transform(band[tr], W)); b.append(csp_transform(band[te], W))
    return np.concatenate(a, axis=1), np.concatenate(b, axis=1)


def tangent_features(X):
    """X (n,ch,T) -> (n, ch*(ch+1)/2) covariance tangent vectors."""
    n, ch, T = X.shape
    iu = np.triu_indices(ch)
    out = np.empty((n, len(iu[0])), dtype=np.float64)
    for i in range(n):
        C = X[i] @ X[i].T / T
        C += 1e-6 * np.eye(ch)
        w, V = eigh(C)
        logC = V @ np.diag(np.log(np.maximum(w, 1e-9))) @ V.T
        out[i] = logC[iu]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="BCIC-IV-2a dev-only further optimization")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    X, y, subj = load()
    m = np.isin(subj, DEV)
    X, y, subj = X[m], y[m], subj[m]
    bp = bandpower_trials(X)
    mu = bandpass_epochs(X.astype(np.float64), FS, (8.0, 13.0)).astype(np.float32)
    beta = bandpass_epochs(X.astype(np.float64), FS, (13.0, 30.0)).astype(np.float32)
    wide = bandpass_epochs(X.astype(np.float64), FS, (8.0, 30.0)).astype(np.float32)
    mu, beta, wide = ea_whiten(mu, subj), ea_whiten(beta, subj), ea_whiten(wide, subj)
    tang = tangent_features(wide)
    plans = ["ea_csp_mu_beta1", "ea_csp_mu_beta2", "ea_csp_mu_beta1_logreg",
             "ea_csp_wide1", "ea_tangent_lda", "ea_bp110_lda"]

    def predict(plan, tr, te):
        if plan == "ea_bp110_lda":
            clf = make_clf("lda"); clf.fit(bp[tr].reshape(len(tr), -1), y[tr])
            return clf.predict(bp[te].reshape(len(te), -1))
        if plan == "ea_tangent_lda":
            clf = make_clf("lda"); clf.fit(tang[tr], y[tr]); return clf.predict(tang[te])
        if plan == "ea_csp_wide1":
            Ftr, Fte = csp_band(wide, tr, te, y, 1); clf = make_clf("lda")
        elif plan == "ea_csp_mu_beta1":
            Ftr, Fte = csp_band(mu, tr, te, y, 1); Ftr2, Fte2 = csp_band(beta, tr, te, y, 1)
            Ftr, Fte = np.concatenate([Ftr, Ftr2], 1), np.concatenate([Fte, Fte2], 1); clf = make_clf("lda")
        elif plan == "ea_csp_mu_beta2":
            Ftr, Fte = csp_band(mu, tr, te, y, 2); Ftr2, Fte2 = csp_band(beta, tr, te, y, 2)
            Ftr, Fte = np.concatenate([Ftr, Ftr2], 1), np.concatenate([Fte, Fte2], 1); clf = make_clf("lda")
        elif plan == "ea_csp_mu_beta1_logreg":
            Ftr, Fte = csp_band(mu, tr, te, y, 1); Ftr2, Fte2 = csp_band(beta, tr, te, y, 1)
            Ftr, Fte = np.concatenate([Ftr, Ftr2], 1), np.concatenate([Fte, Fte2], 1); clf = make_clf("logreg")
        else:
            raise ValueError(plan)
        clf.fit(Ftr, y[tr]); return clf.predict(Fte)

    results = {}
    best_pred = None
    for plan in plans:
        pred = np.empty(len(y), dtype=int)
        bas, kaps, f1s = [], [], []
        for s in DEV:
            tr = np.where(subj != s)[0]; te = np.where(subj == s)[0]
            pred[te] = predict(plan, tr, te)
            bas.append(balanced_accuracy_score(y[te], pred[te]))
        ba = float(np.mean(bas)); kap = float(cohen_kappa_score(y, pred)); wf1 = float(f1_score(y, pred, average="weighted"))
        results[plan] = {"ba": ba, "kappa": kap, "weighted_f1": wf1, "folds": [round(float(b), 4) for b in bas]}
    out = {
        "schema": "bcic2a_opt2/v1",
        "dev_subjects": DEV, "test_subjects": [7, 8, 9],
        "note": "dev-only; test 7-9 not read; E3 EA uses unlabeled per-subject data",
        "plans": results,
    }
    p = Path(args.out); p.mkdir(parents=True, exist_ok=True)
    (p / "bcic2a_opt2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for k, v in sorted(results.items(), key=lambda x: -x[1]["ba"]):
        print(f"{k:24s} BA {v['ba']:.4f} Kappa {v['kappa']:.4f} wF1 {v['weighted_f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
