#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_tangent_cache.py — 一次算好每个 train 折的切空间特征并缓存。

动机：Riemann 均值 + 切空间映射是重计算（每个 band 每折 ~6 s），模型拟合可以离线反复试；
把 5 折 × 6 个协方差（raw/delta..gamma）的 train/val 切空间向量存 npz，
后续 `tdbrain_models2.py` 只做建模，不再重算。

只用训练折估计参考均值（无泄漏）。
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tdbrain_riemann import riemann_mean, tangent_feats  # noqa: E402

BANDS = ['raw', 'delta', 'theta', 'alpha', 'beta', 'gamma']


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--covs', default='runs/exp104-tdbrain-riemann-20261113/covs.npz')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    c = np.load(args.covs)
    y, ids, tr, te = c['y'], c['ids'], c['tr'], c['te']
    covs = {b: c[b].astype(np.float64) for b in BANDS}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(tr)), y[tr], ids[tr]))
    store = {'y': y, 'ids': ids, 'tr': tr, 'te': te, 'n_folds': np.array(len(folds))}
    for fi, (a, b) in enumerate(folds):
        store[f'f{fi}_a'] = tr[a]; store[f'f{fi}_b'] = tr[b]
    for fi, (a, b) in enumerate(folds):
        ia, ib = tr[a], tr[b]
        for band in BANDS:
            ref = riemann_mean(covs[band][ia], maxiter=20, tol=1e-6)
            store[f'f{fi}_tr_{band}'] = tangent_feats(covs[band][ia], ref).astype(np.float32)
            store[f'f{fi}_va_{band}'] = tangent_feats(covs[band][ib], ref).astype(np.float32)
        print('fold', fi + 1, 'done', flush=True)
        np.savez_compressed(out / 'tangent_folds.npz', **store)
    # 全 train 的参考（供最终 eval 用）
    refs = {}
    for band in BANDS:
        refs[band] = riemann_mean(covs[band][tr], maxiter=20, tol=1e-6)
        store[f'full_tr_{band}'] = tangent_feats(covs[band][tr], refs[band]).astype(np.float32)
        store[f'full_te_{band}'] = tangent_feats(covs[band][te], refs[band]).astype(np.float32)
    np.savez_compressed(out / 'tangent_folds.npz', **store)
    bp = np.load('runs/exp103-tdbrain-mdd-opt-20261113/features.npz')['X']
    np.savez_compressed(out / 'bp130.npz', X=bp.astype(np.float32), y=y, ids=ids, tr=tr, te=te)
    print('saved', len(store), 'arrays to', out, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
