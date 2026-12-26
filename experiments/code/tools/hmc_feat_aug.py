#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_feat_aug.py — HMC 5 类：z-score 上下文 + 相对功率/差分上下文（train-only）。

在 exp112 结论（ctx±1 + 被试 z-score，logreg，OOF .6976）基础上加：
- rel：4 导 × 5 频带的相对功率（每导减均值）；
- diff：当前 epoch 与 ±1 epoch 的差（过渡信息，N1 常是过渡态）；
- 三种组合的 logreg；类权重 OOF 调（500 组）。
test 不动。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.hmc_n1_v2 import ctx_feats, rel_power  # noqa: E402


def met5(y, p):
    return {'ba': float(balanced_accuracy_score(y, p)), 'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'recall': [float(recall_score(y, p, labels=[k], average='macro')) for k in range(5)]}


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
    # 每被试 z-score
    Xz = X.copy()
    for s in np.unique(subj):
        mm = subj == s
        mu = Xz[mm].mean(0); sd = Xz[mm].std(0) + 1e-6
        Xz[mm] = (Xz[mm] - mu) / sd
    C1 = ctx_feats(Xz, ep, subj, 1)
    rel = rel_power(Xz)
    # 差分上下文：cur - prev / cur - next
    d_prev = C1[:, 28:56] - C1[:, 0:28]
    d_next = C1[:, 28:56] - C1[:, 56:84]
    variants = {
        'z_ctx1': C1,
        'z_ctx1_rel': np.concatenate([C1, rel], 1),
        'z_ctx1_rel_diff': np.concatenate([C1, rel, d_prev, d_next], 1),
    }
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, subj))
    rng = np.random.default_rng(20261113)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, V in variants.items():
        oof = np.zeros((len(y), 5))
        for a, b in folds:
            c = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0))
            c.fit(V[a], y[a]); oof[b] = c.predict_proba(V[b])
        base = met5(y, oof.argmax(1))
        best = (base['ba'], np.ones(5))
        for _ in range(500):
            w = np.exp(rng.normal(0, 0.4, 5)); w /= w.mean()
            ba = balanced_accuracy_score(y, (oof * w).argmax(1))
            if ba > best[0]:
                best = (ba, w)
        results[name] = {'oof': base, 'oof_ba_tuned': float(best[0]), 'weights': [float(x) for x in best[1]],
                         'recall_tuned': [float(recall_score(y, (oof * best[1]).argmax(1), labels=[k], average='macro')) for k in range(5)]}
        np.save(out / f'oof5_{name}.npy', oof.astype(np.float32))
        print(f'{name}: base {base["ba"]:.4f} tuned {best[0]:.4f} n1 {base["recall"][1]:.4f}', flush=True)
    outd = {'schema': 'hmc_feat_aug/v1', 'n_epochs': int(len(y)), 'patients': int(len(np.unique(subj))),
            'cv': 'train patients only, patient 5-fold; test untouched', 'results': results}
    (out / 'hmc_feat_aug.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
