#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_verify_cv.py — 只用 train 343 例，重复 5 折（3 个种子）验证 tan5_bp 结论。

不读 eval；每折重新估 Riemann 均值。用于确认 exp109 的 OOF ~.845 不是某一次折分的偶然。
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--covs', default='runs/exp104-tdbrain-riemann-20261113/covs.npz')
    ap.add_argument('--bp', default='runs/exp108-tdbrain-tan-cache-20261113/bp130.npz')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    c = np.load(args.covs); b = np.load(args.bp)
    y, ids, tr = c['y'], c['ids'], c['tr']
    bp = b['X']
    covs = {band: c[band].astype(np.float64) for band in BANDS}
    ytr = y[tr]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for seed in (1, 7, 20260101):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        preds = {'logreg1': np.zeros((len(tr), 2)), 'logreg05': np.zeros((len(tr), 2))}
        for a, bb in skf.split(np.zeros(len(tr)), ytr):
            ia, ib = tr[a], tr[bb]
            refs = {band: riemann_mean(covs[band][ia], maxiter=20, tol=1e-6) for band in BANDS}
            Xa = np.concatenate([tangent_feats(covs[band][ia], refs[band]) for band in BANDS] + [bp[ia]], axis=1)
            Xb = np.concatenate([tangent_feats(covs[band][ib], refs[band]) for band in BANDS] + [bp[ib]], axis=1)
            for kind, C in (('logreg1', 1.0), ('logreg05', 0.5)):
                m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=C))
                m.fit(Xa, ytr[a]); preds[kind][bb] = m.predict_proba(Xb)
        for kind, p in preds.items():
            results[f'seed{seed}_{kind}'] = {'oof_ba': float(balanced_accuracy_score(ytr, p.argmax(1))),
                                             'oof_auc': float(roc_auc_score(ytr, p[:, 1]))}
        print('seed', seed, {k: round(v['oof_ba'], 4) for k, v in results.items() if k.startswith(f'seed{seed}')}, flush=True)
    bas = [v['oof_ba'] for v in results.values()]
    outd = {'schema': 'tdbrain_verify_cv/v1', 'n': int(len(tr)), 'note': 'train-only repeated 5-fold; eval not used',
            'results': results, 'mean_ba': float(np.mean(bas)), 'sd_ba': float(np.std(bas))}
    (out / 'verify_cv.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print('mean', round(outd['mean_ba'], 4), 'sd', round(outd['sd_ba'], 4), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
