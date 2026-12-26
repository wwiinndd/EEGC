#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_spsw_probe.py — TUEV spsw 是否可从谱形特征学出来（train OOF 二分类探针）。

只用 train（患者 5 折 OOF），不碰 eval：
- 对每个稀有事件类 (spsw=1, pled=3?, eyem=4?) 训练 one-vs-rest 二分类，
  看 AUC / 最佳阈值下的 recall-precision —— 如果 spsw AUC ≈ .5，说明谱形特征没有信号，
  6 类里的 0 recall 不是决策问题而是表示问题。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tuev_repr import feats_variants  # noqa: E402

CLASSES = {0: 'spsw', 1: 'gped', 2: 'pled', 3: 'eyem', 4: 'artf', 5: 'bckg'}


def clf(kind):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0))
    return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, max_features=0.5,
                                class_weight='balanced_subsample', n_jobs=-1, random_state=20261113)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='runs/exp100-tuev-opt-20261113/features.npz')
    ap.add_argument('--variant', default='shape_peak')
    ap.add_argument('--out', required=True)
    ap.add_argument('--models', default='logreg')
    ap.add_argument('--morph', default='')
    ap.add_argument('--add-shape', action='store_true')
    args = ap.parse_args(argv)
    d = np.load(args.features)
    y, g = d['ytr'], d['gtr']
    V = feats_variants(d['Xtr'])[args.variant]
    if args.morph:
        mo = np.load(args.morph)
        V = np.concatenate([mo['Xtr'], V], axis=1) if args.add_shape else mo['Xtr']
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, g))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for cls in (0, 2, 3):          # spsw, pled, eyem
        z = (y == cls).astype(int)
        for kind in args.models.split(','):
            oof = np.zeros(len(y))
            for a, b in folds:
                m = clf(kind); m.fit(V[a], z[a]); oof[b] = m.predict_proba(V[b])[:, 1]
            auc = roc_auc_score(z, oof); ap_ = average_precision_score(z, oof)
            best = {'f1': -1.0, 'thr': 0.5, 'recall': 0.0, 'precision': 0.0}
            for t in np.arange(0.05, 0.96, 0.05):
                r = recall_score(z, (oof >= t).astype(int), zero_division=0)
                p = precision_score(z, (oof >= t).astype(int), zero_division=0)
                f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
                if f1 > best['f1']:
                    best = {'f1': f1, 'thr': float(t), 'recall': float(r), 'precision': float(p)}
            results[f'{CLASSES[cls]}_{kind}'] = {'n_pos': int(z.sum()), 'auc': float(auc), 'ap': float(ap_),
                                                 'best_f1_thr': best['thr'], 'recall@thr': best['recall'],
                                                 'precision@thr': best['precision'], 'best_f1': best['f1']}
            print(f'{CLASSES[cls]}_{kind}: n={z.sum()} auc={auc:.4f} ap={ap_:.4f} '
                  f'recall@{best["thr"]:.2f}={best["recall"]:.3f} prec={best["precision"]:.3f}', flush=True)
    outd = {'schema': 'tuev_spsw_probe/v1', 'train': int(len(y)), 'variant': args.variant,
            'note': 'train-OOF one-vs-rest probes; eval untouched', 'results': results}
    (out / 'spsw_probe.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
