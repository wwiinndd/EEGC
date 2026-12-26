#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_morph_models.py — TUEV 形态特征建模（缓存 morph + bandpower/shape）。

输入：
- `runs/exp113-tuev-morph-20261113/morph.npz`（每通道形态 11 × 16 + 跨通道 12 + 多尺度能量 6×16）
- `runs/exp100-tuev-opt-20261113/features.npz`（80 维 log bandpower，用来拼 shape）

选择/类权重只在 train OOF；eval 对选中 plan 跑一次（开发估计）。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tuev_repr import feats_variants, macro_ba_weights, met  # noqa: E402


def clf(kind):
    if kind == 'logreg1':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0))
    if kind == 'et_deep':
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=1, max_features=0.5,
                                    class_weight='balanced_subsample', n_jobs=-1, random_state=20261113)
    raise KeyError(kind)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--morph', default='runs/exp113-tuev-morph-20261113/morph.npz')
    ap.add_argument('--features', default='runs/exp100-tuev-opt-20261113/features.npz')
    ap.add_argument('--out', required=True)
    ap.add_argument('--models', default='logreg1,et_deep')
    ap.add_argument('--plans', default='morph,morph_bp,morph_shape')
    args = ap.parse_args(argv)
    m = np.load(args.morph)
    d = np.load(args.features)
    Mtr, Mte = m['Xtr'], m['Xte']
    assert (m['ytr'] == d['ytr']).all() and (m['yte'] == d['yte']).all()
    ytr, gtr, yte = d['ytr'], d['gtr'], d['yte']
    Vtr, Vte = feats_variants(d['Xtr']), feats_variants(d['Xte'])
    plans = {
        'morph': (Mtr, Mte),
        'morph_bp': (np.concatenate([Mtr, Vtr['bp']], 1), np.concatenate([Mte, Vte['bp']], 1)),
        'morph_shape': (np.concatenate([Mtr, Vtr['shape']], 1), np.concatenate([Mte, Vte['shape']], 1)),
    }
    keep = [p for p in args.plans.split(',') if p in plans]
    plans = {k: plans[k] for k in keep}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261113)
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(ytr)), ytr, gtr))
    results = {}; planmap = {}
    for pname, (A, B) in plans.items():
        for kind in args.models.split(','):
            oof = np.zeros((len(ytr), 6))
            for a, b in folds:
                c = clf(kind); c.fit(A[a], ytr[a]); oof[b] = c.predict_proba(A[b])
            base = balanced_accuracy_score(ytr, oof.argmax(1))
            tuned, w = macro_ba_weights(ytr, oof, rng)
            key = f'{pname}_{kind}'
            results[key] = {'oof_ba': float(base), 'oof_ba_tuned': float(tuned), 'weights': [float(x) for x in w]}
            planmap[key] = (pname, kind)
            np.save(out / f'oof_{key}.npy', oof.astype(np.float32))
            print(f'{key}: base {base:.4f} tuned {tuned:.4f}', flush=True)
    best = max(results, key=lambda k: results[k]['oof_ba_tuned'])
    print('selected by train OOF:', best, flush=True)
    pname, kind = planmap[best]
    A, B = plans[pname]
    c = clf(kind); c.fit(A, ytr); proba = c.predict_proba(B)
    w = np.asarray(results[best]['weights'])
    outd = {'schema': 'tuev_morph_models/v1', 'train': int(len(ytr)), 'eval': int(len(yte)), 'dim': int(Mtr.shape[1]),
            'selected': best, 'oof': results,
            'eval_base': met(yte, proba.argmax(1)),
            'eval_tuned': met(yte, (proba * w).argmax(1)),
            'note': 'morphology features from exp113; models/weights on train OOF; eval once (development)'}
    (out / 'tuev_morph_models.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({k: outd[k] for k in ('selected', 'eval_base', 'eval_tuned')}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
