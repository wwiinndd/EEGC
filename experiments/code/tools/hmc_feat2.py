#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_feat2.py — HMC 5 类：从缓存派生频带比/斜率/相对功率（不重读 EDF），train-only。

缓存 28 维已含 4 EEG × 5 频带 log 功率；这里派生：
- 每导 9 个频带比（log 差）：delta/theta, theta/alpha, alpha/sigma, sigma/beta,
  delta/alpha, theta/sigma, delta/sigma, beta/theta, alpha/beta；
- 每导 5 个相对功率（减该导均值）；
- EMG/EOG 与总功率保留。
再拼 ctx±1 与 ±1 差分，logreg / HGB，train 患者 5 折 OOF，类权重 OOF 调。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.hmc_n1_v2 import ctx_feats  # noqa: E402

RATIOS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 2), (1, 3), (0, 3), (4, 1), (2, 4)]


def met5(y, p):
    return {'ba': float(balanced_accuracy_score(y, p)), 'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'recall': [float(recall_score(y, p, labels=[k], average='macro')) for k in range(5)]}


def derive(F):
    B = F[:, :20].reshape(len(F), 4, 5)              # (n, ch, band)
    rel = (B - B.mean(2, keepdims=True)).reshape(len(F), -1)
    ratios = np.concatenate([B[:, :, i] - B[:, :, j] for i, j in RATIOS], axis=1)  # (n, 4*9)
    return np.concatenate([F, rel, ratios], axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='runs/exp106-hmc-featcache-20261113/hmc_features.npz')
    ap.add_argument('--meta', default='runs/exp106-hmc-featcache-20261113/hmc_features.json')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    d = np.load(args.features); X, y, subj, ep = d['X'], d['y'], d['subj'], d['epoch']
    subs = list(d['subjects']); meta = json.load(open(args.meta, encoding='utf-8'))
    codes = {s: i for i, s in enumerate(subs)}
    m = np.isin(subj, [codes[s] for s in meta['train_subjects']])
    X, y, subj, ep = X[m], y[m], subj[m], ep[m]
    for s in np.unique(subj):
        mm = subj == s
        mu = X[mm].mean(0); sd = X[mm].std(0) + 1e-6
        X[mm] = (X[mm] - mu) / sd
    F = derive(X)
    n = len(F)
    C1 = ctx_feats(F, ep, subj, 1)
    prev = np.arange(n); nxt = np.arange(n)
    for s in np.unique(subj):
        idx = np.where(subj == s)[0]
        prev[idx[1:]] = idx[:-1]; nxt[idx[:-1]] = idx[1:]
    variants = {'derived_ctx1': C1,
                'derived_ctx1_diff': np.concatenate([C1, F - F[prev], F - F[nxt]], axis=1)}
    folds = list(GroupKFold(n_splits=5).split(np.zeros(n), y, subj))
    rng = np.random.default_rng(20261113)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, V in variants.items():
        for mname in ('logreg', 'hgb'):
            oof = np.zeros((n, 5))
            for a, b in folds:
                if mname == 'logreg':
                    c = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight='balanced', C=1.0))
                else:
                    c = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=31,
                                                       early_stopping=True, validation_fraction=0.1,
                                                       random_state=20261113)
                c.fit(V[a], y[a]); oof[b] = c.predict_proba(V[b])
            base = met5(y, oof.argmax(1))
            best = (base['ba'], np.ones(5))
            for _ in range(500):
                w = np.exp(rng.normal(0, 0.4, 5)); w /= w.mean()
                ba = balanced_accuracy_score(y, (oof * w).argmax(1))
                if ba > best[0]:
                    best = (ba, w)
            key = f'{name}_{mname}'
            results[key] = {'base': base, 'tuned_ba': float(best[0]), 'weights': [float(x) for x in best[1]],
                            'recall_tuned': [float(recall_score(y, (oof * best[1]).argmax(1), labels=[k], average='macro')) for k in range(5)]}
            np.save(out / f'oof5_{key}.npy', oof.astype(np.float32))
            print(f'{key}: base {base["ba"]:.4f} tuned {best[0]:.4f} n1 {base["recall"][1]:.4f}', flush=True)
    outd = {'schema': 'hmc_feat2/v1', 'n_epochs': int(n), 'patients': int(len(np.unique(subj))),
            'cv': 'train patients only, patient 5-fold; test untouched', 'results': results}
    (out / 'hmc_feat2.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
