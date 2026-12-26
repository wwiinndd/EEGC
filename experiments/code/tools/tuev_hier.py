#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_hier.py — TUEV 两级分类：bckg vs event，再在 event 内 5 类。

动机：6 类里 bckg 占 64%，单层分类器的 macro BA 被大类主导；先做二分类再事件内细分，
通常能同时提升 bckg 与事件类 recall。只用 exp100 缓存特征（shape_peak 284 维）。
选择/权重只在 train OOF；eval 对选中方案跑一次（开发估计）。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tuev_repr import feats_variants, macro_ba_weights, met  # noqa: E402


def clf(kind):
    if kind == 'logreg1':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0))
    if kind == 'et':
        return ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2, max_features='sqrt',
                                    class_weight='balanced_subsample', n_jobs=-1, random_state=20261113)
    raise KeyError(kind)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='runs/exp100-tuev-opt-20261113/features.npz')
    ap.add_argument('--out', required=True)
    ap.add_argument('--variant', default='shape_peak')
    args = ap.parse_args(argv)
    d = np.load(args.features)
    ytr, gtr, Xte, yte = d['ytr'], d['gtr'], d['Xte'], d['yte']
    Vtr = feats_variants(d['Xtr'])[args.variant]
    Vte = feats_variants(Xte)[args.variant]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261113)
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(ytr)), ytr, gtr))
    results = {}
    for kind in ('logreg1', 'et'):
        # stage 1: bckg vs event
        o1 = np.zeros(len(ytr)); o2 = np.zeros((len(ytr), 5))
        for a, b in folds:
            z = (ytr[a] == 5).astype(int)
            m1 = clf(kind); m1.fit(Vtr[a], z); o1[b] = m1.predict_proba(Vtr[b])[:, 1]
            ev = ytr[a] != 5
            m2 = clf(kind); m2.fit(Vtr[a][ev], ytr[a][ev])
            o2[b] = m2.predict_proba(Vtr[b])
        P = np.concatenate([(1 - o1)[:, None] * o2, o1[:, None]], axis=1)   # 0..4 events, 5 bckg
        ev_all = ytr != 5
        event5_ba = balanced_accuracy_score(ytr[ev_all], o2[ev_all].argmax(1))
        hier_ba = balanced_accuracy_score(ytr, P.argmax(1))
        tuned, w = macro_ba_weights(ytr, P, rng)
        results[f'hier_{kind}'] = {'stage1_ba': float(balanced_accuracy_score((ytr == 5).astype(int), (o1 >= .5).astype(int))),
                                   'event_only_5class_ba': float(event5_ba),
                                   'hier_ba': float(hier_ba), 'hier_ba_tuned': float(tuned),
                                   'weights': [float(x) for x in w]}
        np.save(out / f'oof_hier_{kind}_p1.npy', o1.astype(np.float32))
        np.save(out / f'oof_hier_{kind}_p2.npy', o2.astype(np.float32))
        print(f'hier_{kind}: s1 {results[f"hier_{kind}"]["stage1_ba"]:.4f} event5 {event5_ba:.4f} '
              f'hier {hier_ba:.4f} tuned {tuned:.4f}', flush=True)
    best = max(results, key=lambda k: results[k]['hier_ba_tuned'])
    kind = best.split('_', 1)[1]
    # eval 一次
    z = (ytr == 5).astype(int)
    m1 = clf(kind); m1.fit(Vtr, z)
    ev = ytr != 5
    m2 = clf(kind); m2.fit(Vtr[ev], ytr[ev])
    p1 = m1.predict_proba(Vte)[:, 1]; p2 = m2.predict_proba(Vte)
    P = np.concatenate([(1 - p1)[:, None] * p2, p1[:, None]], axis=1)
    w = np.asarray(results[best]['weights'])
    outd = {'schema': 'tuev_hier/v1', 'variant': args.variant, 'train': int(len(ytr)), 'eval': int(len(yte)),
            'selected': best, 'oof': results,
            'eval_base': met(yte, P.argmax(1)),
            'eval_tuned': met(yte, (P * w).argmax(1)),
            'note': 'two-stage (bckg vs event, then 5-class events); weights from train OOF; eval once (development)'}
    (out / 'tuev_hier.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({k: outd[k] for k in ('selected', 'eval_base', 'eval_tuned')}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
