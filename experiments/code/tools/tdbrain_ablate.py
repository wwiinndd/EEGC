#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_ablate.py — TDBrain tan5_bp 是否靠记录层捷径（增益/幅度）？

三种对照（全部 train-only OOF，不读 eval）：
1. `tan5_cov+bp`：原方案复核；
2. `tan5_corr+bp`：把每个协方差换成相关矩阵（除以各导 sqrt(var)，去掉整体增益）；
3. `tan5_corr+bp_z`：相关矩阵切空间 + 每被试 bandpower z-score（去掉被试级偏移）；
4. permutation：打乱 train 标签，检查管线不产生 >.5 的 BA。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tdbrain_riemann import riemann_mean, tangent_feats  # noqa: E402

BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']


def to_corr(C):
    d = np.sqrt(np.clip(np.diagonal(C, axis1=-2, axis2=-1), 1e-12, None))
    return C / (d[..., :, None] * d[..., None, :])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--covs', default='runs/exp104-tdbrain-riemann-20261113/covs.npz')
    ap.add_argument('--bp', default='runs/exp108-tdbrain-tan-cache-20261113/bp130.npz')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    c = np.load(args.covs); b = np.load(args.bp)
    y, tr = c['y'], c['tr']
    bp = b['X'].astype(np.float64)
    covs = {band: c[band].astype(np.float64) for band in BANDS}
    corr = {band: to_corr(covs[band]) for band in BANDS}
    ytr = y[tr]
    # 被试级 z-score（无标签）
    bp_z = bp.copy()
    mu = bp.mean(1, keepdims=True); sd = bp.std(1, keepdims=True) + 1e-6
    bp_z = (bp_z - mu) / sd
    skf = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=20261113).split(np.zeros(len(tr)), ytr))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    results = {}

    def run(name, mats, bp_use, labels, seed=0):
        preds = np.zeros((len(tr), 2))
        for a, bb in skf:
            ia, ib = tr[a], tr[bb]
            refs = {band: riemann_mean(mats[band][ia], maxiter=20, tol=1e-6) for band in BANDS}
            Xa = np.concatenate([tangent_feats(mats[band][ia], refs[band]) for band in BANDS] + [bp_use[ia]], axis=1)
            Xb = np.concatenate([tangent_feats(mats[band][ib], refs[band]) for band in BANDS] + [bp_use[ib]], axis=1)
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=0.5))
            m.fit(Xa, labels[a]); preds[bb] = m.predict_proba(Xb)
        ba = balanced_accuracy_score(labels, preds.argmax(1)); auc = roc_auc_score(labels, preds[:, 1])
        results[name] = {'oof_ba': float(ba), 'oof_auc': float(auc)}
        print(name, 'ba', round(ba, 4), 'auc', round(auc, 4), flush=True)

    run('tan5_cov_bp', covs, bp, ytr)
    run('tan5_corr_bp', corr, bp, ytr)
    run('tan5_corr_bp_z', corr, bp_z, ytr)
    rng = np.random.default_rng(0)
    run('perm_tan5_cov_bp', covs, bp, rng.permutation(ytr))
    outd = {'schema': 'tdbrain_ablate/v1', 'n_train': int(len(tr)),
            'note': 'train-only OOF ablations; eval untouched; correlation matrices remove per-channel gain; bp_z removes subject-level offset'}
    outd['results'] = results
    (out / 'ablate.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
