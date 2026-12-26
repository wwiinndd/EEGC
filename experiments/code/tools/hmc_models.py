#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_models.py — HMC 5 类：非线性模型（HistGB / ExtraTrees），train-only patient 5 折。

用 exp106 特征缓存；特征 = ±1 epoch 上下文（84 维）+ 相对频带功率（20 维）。
所有选择只在 train 患者 OOF 上；test 不动。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold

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
    print('train epochs', len(y), 'patients', len(np.unique(subj)), flush=True)

    rel = rel_power(X)
    variants = {
        'ctx1': ctx_feats(X, ep, subj, 1),
        'ctx1_rel': np.concatenate([ctx_feats(X, ep, subj, 1), rel], axis=1),
        'ctx2_rel': np.concatenate([ctx_feats(X, ep, subj, 2), rel], axis=1),
    }
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, subj))
    rng = np.random.default_rng(20261113)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for vname, V in variants.items():
        for mname in ('hgb', 'et'):
            oof = np.zeros((len(y), 5))
            for a, b in folds:
                if mname == 'hgb':
                    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                                         early_stopping=True, validation_fraction=0.1,
                                                         random_state=20261113)
                else:
                    clf = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=5, max_features=0.3,
                                               class_weight='balanced_subsample', n_jobs=-1,
                                               random_state=20261113)
                clf.fit(V[a], y[a]); oof[b] = clf.predict_proba(V[b])
            base = met5(y, oof.argmax(1))
            best = (base['ba'], np.ones(5))
            for _ in range(600):
                w = np.exp(rng.normal(0, 0.4, 5)); w /= w.mean()
                ba = balanced_accuracy_score(y, (oof * w).argmax(1))
                if ba > best[0]:
                    best = (ba, w)
            results[f'{vname}_{mname}'] = {'oof': base, 'oof_ba_tuned': float(best[0]),
                                           'weights': [float(x) for x in best[1]],
                                           'recall_tuned': [float(recall_score(y, (oof * best[1]).argmax(1),
                                                                              labels=[k], average='macro')) for k in range(5)]}
            np.save(out / f'oof5_{vname}_{mname}.npy', oof.astype(np.float32))
            print(f'{vname}_{mname}: base {base["ba"]:.4f} tuned {best[0]:.4f} n1 {base["recall"][1]:.4f}', flush=True)
    outd = {'schema': 'hmc_models/v1', 'n_epochs': int(len(y)), 'patients': int(len(np.unique(subj))),
            'cv': 'train patients only, patient 5-fold; test untouched', 'results': results}
    (out / 'hmc_models.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print('best', max(results, key=lambda k: results[k]['oof_ba_tuned']), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
