#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_repr.py — TUEV 官方 refine：缓存 80 维 log bandpower 上的表示/模型扫。

只重读 exp100 缓存（不 reread 113k pkl）。选择（模型/类权重）只在 train OOF；
eval 对 OOF 选中的 plan 只跑一次，作为开发估计（eval 已被前序实验复用）。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
NB, NCH = 5, 16


def feats_variants(X):
    B = X.reshape(-1, NB, NCH)                       # band-major
    rel = B - B.mean(1, keepdims=True)               # 相对频带功率（每导去均值）
    xb = np.arange(NB); xc = xb - xb.mean(); sxx = float((xc ** 2).sum())
    Bc = B - B.mean(1, keepdims=True)
    sl = np.einsum('b,nbc->nc', xc, Bc) / sxx        # (n, ch) 频带斜率
    ic = B.mean(1) - sl * xb.mean()                  # (n, ch) 截距
    slope = np.concatenate([sl, ic], axis=1)          # (n, 2*ch)
    spread = np.stack([B[:, b, :].std(1) for b in range(NB)], axis=1)
    peak = np.argmax(B, axis=1)                      # (n, ch) 峰值频带 index
    peak_oh = np.stack([(peak == b).astype(float) for b in range(NB)], axis=1).reshape(len(X), -1)  # (n, ch*5)
    return {
        'bp': X,
        'rel': rel.reshape(len(X), -1),
        'shape': np.concatenate([rel.reshape(len(X), -1), slope, spread], axis=1),
        'shape_peak': np.concatenate([rel.reshape(len(X), -1), slope, spread, peak_oh], axis=1),
    }


def clf(kind):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0))
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    if kind == 'et':
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, max_features='sqrt',
                                    class_weight='balanced_subsample', n_jobs=-1, random_state=20261113)
    if kind == 'et_deep':
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=1, max_features=0.5,
                                    class_weight='balanced_subsample', n_jobs=-1, random_state=20261113)
    raise KeyError(kind)


def macro_ba_weights(y, proba, rng, n_iter=600):
    base = balanced_accuracy_score(y, proba.argmax(1))
    best = (base, np.ones(6))
    for _ in range(n_iter):
        w = np.exp(rng.normal(0, 0.45, 6)); w /= w.mean()
        ba = balanced_accuracy_score(y, (proba * w).argmax(1))
        if ba > best[0]:
            best = (ba, w)
    return best


def met(y, p):
    return {'ba': float(balanced_accuracy_score(y, p)), 'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'macro_f1': float(f1_score(y, p, average='macro')),
            'recall': [float(recall_score(y, p, labels=[k], average='macro')) for k in range(6)]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='runs/exp100-tuev-opt-20261113/features.npz')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    d = np.load(args.features)
    Xtr, ytr, gtr = d['Xtr'], d['ytr'], d['gtr']
    Xte, yte = d['Xte'], d['yte']
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    Vtr, Vte = feats_variants(Xtr), feats_variants(Xte)
    rng = np.random.default_rng(20261113)
    results = {}; planmap = {}
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(ytr)), ytr, gtr))
    for fname in ['bp', 'rel', 'shape', 'shape_peak']:
        for kind in (['logreg', 'lda'] if fname in ('bp', 'rel') else ['logreg', 'lda', 'et']):
            X = Vtr[fname]
            oof = np.zeros((len(ytr), 6))
            for a, b in folds:
                m = clf(kind); m.fit(X[a], ytr[a]); oof[b] = m.predict_proba(X[b])
            base_ba = balanced_accuracy_score(ytr, oof.argmax(1))
            tuned_ba, w = macro_ba_weights(ytr, oof, rng)
            key = f'{fname}_{kind}'
            results[key] = {'oof_ba': float(base_ba), 'oof_ba_tuned': float(tuned_ba), 'weights': [float(x) for x in w]}
            planmap[key] = (fname, kind)
            np.save(out / f'oof_{key}.npy', oof.astype(np.float32))
            print(f'{key}: base {base_ba:.4f} tuned {tuned_ba:.4f}', flush=True)
    # 额外：最好的两个表示 + ET deep
    for fname in ['shape', 'shape_peak']:
        X = Vtr[fname]
        oof = np.zeros((len(ytr), 6))
        for a, b in folds:
            m = clf('et_deep'); m.fit(X[a], ytr[a]); oof[b] = m.predict_proba(X[b])
        base_ba = balanced_accuracy_score(ytr, oof.argmax(1))
        tuned_ba, w = macro_ba_weights(ytr, oof, rng)
        key = f'{fname}_et_deep'
        results[key] = {'oof_ba': float(base_ba), 'oof_ba_tuned': float(tuned_ba), 'weights': [float(x) for x in w]}
        planmap[key] = (fname, 'et_deep')
        np.save(out / f'oof_{key}.npy', oof.astype(np.float32))
        print(f'{key}: base {base_ba:.4f} tuned {tuned_ba:.4f}', flush=True)

    best = max(results, key=lambda k: results[k]['oof_ba_tuned'])
    print('selected by train OOF:', best, flush=True)
    fname, kind = planmap[best]
    m = clf(kind); m.fit(Vtr[fname], ytr)
    proba = m.predict_proba(Vte)
    w = np.asarray(results[best]['weights'])
    outd = {'schema': 'tuev_repr/v1', 'train': int(len(ytr)), 'eval': int(len(yte)),
            'selected': best, 'oof': results,
            'eval_base': met(yte, proba.argmax(1)),
            'eval_tuned': met(yte, (proba * w).argmax(1)),
            'note': 'models/weights selected on train OOF only; eval once for selected plan (development estimate)'}
    (out / 'tuev_repr.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({k: outd[k] for k in ('selected', 'eval_base', 'eval_tuned')}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
