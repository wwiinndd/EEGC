#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_label_curve.py — TDBrain MDD vs healthy 的 20/50/100 标签曲线（train-only）。

设计（不读 eval）：
- 只用 train 343 例；对每个 N ∈ {20,50,100}（每类），随机抽 N 例/类作为「有标签训练集」，
  其余 train 例作为验证集，重复 R=10 次；
- 两种表示：bp130（Welch bandpower）与 tan5_bp（exp108 全 train 切空间 + bp130；
  切空间参考均值是无监督的，用全 train 估计，不涉及标签）；
- 模型固定 logreg(C=0.5, balanced)，不调参；报告 BA 均值 ± sd。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tan', default='runs/exp108-tdbrain-tan-cache-20261113/tangent_folds.npz')
    ap.add_argument('--bp', default='runs/exp108-tdbrain-tan-cache-20261113/bp130.npz')
    ap.add_argument('--out', required=True)
    ap.add_argument('--reps', type=int, default=10)
    args = ap.parse_args(argv)
    s = np.load(args.tan); b = np.load(args.bp)
    y, tr = s['y'], s['tr']
    bp = b['X']
    Xbp = bp[tr]
    Xtan = np.concatenate([s[f'full_tr_{bd}'] for bd in BANDS] + [bp[tr]], axis=1)
    ytr = y[tr]
    rng = np.random.default_rng(20261113)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, X in (('bp130', Xbp), ('tan5_bp', Xtan)):
        for N in (20, 50, 100):
            bas = []
            for r in range(args.reps):
                idx_tr, idx_va = [], []
                for cls in (0, 1):
                    pool = np.where(ytr == cls)[0]
                    pick = rng.choice(pool, size=N, replace=False)
                    rest = np.setdiff1d(pool, pick)
                    idx_tr.append(pick); idx_va.append(rest)
                a = np.concatenate(idx_tr); v = np.concatenate(idx_va)
                m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=0.5))
                m.fit(X[a], ytr[a])
                bas.append(balanced_accuracy_score(ytr[v], m.predict(X[v])))
            res[f'{name}_N{N}'] = {'mean_ba': float(np.mean(bas)), 'sd_ba': float(np.std(bas)),
                                   'n_labeled': 2 * N, 'n_val_mean': float(len(tr) - 2 * N)}
            print(f'{name} N={N}: BA {np.mean(bas):.4f} ± {np.std(bas):.4f}', flush=True)
    outd = {'schema': 'tdbrain_label_curve/v1', 'n_train': int(len(tr)), 'reps': args.reps,
            'model': 'logreg C=0.5 balanced (fixed)', 'note': 'train-only subsampling; eval untouched; val = rest of train',
            'results': res}
    (out / 'label_curve.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
