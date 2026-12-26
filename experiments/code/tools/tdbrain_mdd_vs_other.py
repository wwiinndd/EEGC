#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_mdd_vs_other.py — TDBrain：MDD vs 其他诊断（剔除 healthy），检验 MDD 特异性。

轴检验（exp121）显示 MDD-vs-healthy 模型主要区分「健康 vs 有病」。如果把 healthy 全部剔除，
只留 MDD（311）vs OTHER（546），若 BA 仍只有 ~.5–.6，则 MDD 在 restEC 频谱上确实不可分。
用 exp116 已缓存特征（bp130 + 5 频带协方差）；新任务固定 70/30 split，eval 首次且唯一一次。
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tdbrain_riemann import riemann_mean, tangent_feats  # noqa: E402

BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']


def met(y, p, proba):
    return {'ba': float(balanced_accuracy_score(y, p)), 'auc': float(roc_auc_score(y, proba)),
            'kappa': float(cohen_kappa_score(y, p)), 'weighted_f1': float(f1_score(y, p, average='weighted'))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='runs/exp116-tdbrain-official-20261113/features.npz')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    d = np.load(args.features)
    ids, y_all, bp = d['ids'], d['y'], d['bp']
    covs = {b: d[b].astype(np.float64) for b in BANDS}
    rows = {r['TDBRAIN_ID']: r for r in csv.DictReader(open('data/imports/tdbrain/participants.csv', encoding='utf-8'))}
    ind = np.array([rows[i]['indication'].strip().upper() for i in ids])
    keep = np.where((ind == 'MDD') | ((ind != 'MDD') & (ind != 'HEALTHY')))[0]
    y = (ind[keep] == 'MDD').astype(int)
    print('n', len(keep), 'MDD', int(y.sum()), 'OTHER', int((1 - y).sum()), flush=True)
    tr, te = train_test_split(np.arange(len(keep)), test_size=.3, stratify=y, random_state=20261113)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ytr = y[tr]
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(tr)), ytr, ids[keep][tr]))
    plans = ['bp', 'tan5', 'tan5_bp']
    kinds = ['logreg1', 'logreg05']
    oof = {(p, k): np.zeros((len(tr), 2)) for p in plans for k in kinds}
    for fi, (a, b) in enumerate(folds):
        ia, ib = keep[tr[a]], keep[tr[b]]
        refs = {band: riemann_mean(covs[band][ia]) for band in BANDS}
        Ta = {band: tangent_feats(covs[band][ia], refs[band]) for band in BANDS}
        Tb = {band: tangent_feats(covs[band][ib], refs[band]) for band in BANDS}
        Xa = {'bp': bp[ia], 'tan5': np.concatenate([Ta[bd] for bd in BANDS], 1),
              'tan5_bp': np.concatenate([Ta[bd] for bd in BANDS] + [bp[ia]], 1)}
        Xb = {'bp': bp[ib], 'tan5': np.concatenate([Tb[bd] for bd in BANDS], 1),
              'tan5_bp': np.concatenate([Tb[bd] for bd in BANDS] + [bp[ib]], 1)}
        for p in plans:
            for k in kinds:
                C = 1.0 if k == 'logreg1' else 0.5
                m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=C))
                m.fit(Xa[p], ytr[a]); oof[(p, k)][b] = m.predict_proba(Xb[p])
        print('fold', fi + 1, flush=True)
    results = {}
    for (p, k), o in oof.items():
        results[f'{p}_{k}'] = {'oof_ba': float(balanced_accuracy_score(ytr, o.argmax(1))),
                               'oof_auc': float(roc_auc_score(ytr, o[:, 1]))}
        print(f'{p}_{k} oof_ba {results[f"{p}_{k}"]["oof_ba"]:.4f}', flush=True)
    best = max(results, key=lambda x: results[x]['oof_ba'])
    p, k = best.rsplit('_', 1)
    refs = {band: riemann_mean(covs[band][keep[tr]]) for band in BANDS}
    Ta = {band: tangent_feats(covs[band][keep[tr]], refs[band]) for band in BANDS}
    Tb = {band: tangent_feats(covs[band][keep[te]], refs[band]) for band in BANDS}
    A = {'bp': bp[keep[tr]], 'tan5': np.concatenate([Ta[bd] for bd in BANDS], 1),
         'tan5_bp': np.concatenate([Ta[bd] for bd in BANDS] + [bp[keep[tr]]], 1)}[p]
    B = {'bp': bp[keep[te]], 'tan5': np.concatenate([Tb[bd] for bd in BANDS], 1),
         'tan5_bp': np.concatenate([Tb[bd] for bd in BANDS] + [bp[keep[te]]], 1)}[p]
    C = 1.0 if k == 'logreg1' else 0.5
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=C))
    m.fit(A, y[tr]); proba = m.predict_proba(B)
    outd = {'schema': 'tdbrain_mdd_vs_other/v1', 'n': int(len(keep)), 'mdd': int(y.sum()),
            'n_train': int(len(tr)), 'n_eval': int(len(te)), 'selected': best, 'oof': results,
            'eval': met(y[te], proba.argmax(1), proba[:, 1]),
            'note': 'healthy excluded; MDD vs other diagnoses; first and only eval for this task'}
    (out / 'mdd_vs_other.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(outd['eval'], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
