#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_tangent_band.py — BCIC-IV-2a dev-only：分频带协方差切空间（mu/beta）。

dev = sub01–06（test 7–9 不碰）。协议沿用 bcic2a_automl：EA（按 subject_session 分组）
→ 每 trial 的 mu/beta 频带协方差 → 与全宽频协方差一起做切空间（逐 trial log 映射）
→ 外层 LOSO（留一被试）+ 内层选 plan；报告外层 OOF BA。与既往 dev .4997 对照。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'pipelines'))
from tools.bcic2a_rf import load  # noqa: E402
from tools.bcic2a_opt3 import ea  # noqa: E402
from pipelines.primitives import bandpass_epochs  # noqa: E402

FS = 250.0; DEV = [1, 2, 3, 4, 5, 6]


def covs_tangent(X, bands):
    """X: (n,ch,T) 已 EA；返回每个 band 的切空间向量拼接"""
    n, ch, T = X.shape
    iu = np.triu_indices(ch)
    outs = []
    for lo, hi in bands:
        Y = bandpass_epochs(X.astype(np.float64), FS, (lo, hi)).astype(np.float64)
        F = np.empty((n, len(iu[0])))
        for i in range(n):
            C = Y[i] @ Y[i].T / Y.shape[2]
            C += 1e-6 * np.trace(C) / ch * np.eye(ch)
            w, V = eigh(C); w = np.maximum(w, 1e-12)
            L = V @ np.diag(np.log(w)) @ V.T
            v = L[iu]; off = iu[0] != iu[1]; v[off] *= np.sqrt(2)
            F[i] = v
        outs.append(F)
    return np.concatenate(outs, axis=1)


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0))


def met(y, p):
    return {'ba': float(balanced_accuracy_score(y, p)), 'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted'))}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); args = ap.parse_args(argv)
    X, y, subj = load(); m = np.isin(subj, DEV); X, y, subj = X[m], y[m], subj[m]
    rows = list(__import__('csv').DictReader(open('/home/argonaut/DataDisk/Action/BNCI2014_001/meta.csv', encoding='utf-8')))
    sess = np.array([r['session'] for r in rows])[m]
    groups = np.array([f'{s}_{t}' for s, t in zip(subj, sess)])
    Xe = ea(X.astype(np.float64), groups)
    feats = {
        'tan_mu': covs_tangent(Xe, [(8, 13)]),
        'tan_mu_beta': covs_tangent(Xe, [(8, 13), (13, 30)]),
        'tan_full': covs_tangent(Xe, [(8, 30)]),
    }
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res = {'schema': 'bcic2a_tangent_band/v1', 'n_trials': int(len(y)), 'dev_subjects': DEV,
           'note': 'dev-only; test 7-9 untouched; EA by subject_session; per-trial band covariance tangent'}
    for fname, F in feats.items():
        for kind in ('lda', 'logreg'):
            oof = np.empty(len(y), dtype=int)
            for a, b in GroupKFold(n_splits=6).split(F, y, subj):
                c = clf(kind); c.fit(F[a], y[a]); oof[b] = c.predict(F[b])
            res[f'{fname}_{kind}'] = met(y, oof)
            print(f'{fname}_{kind}', {k: round(v, 4) for k, v in res[f'{fname}_{kind}'].items()}, flush=True)
    (out / 'bcic2a_tangent_band.json').write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
