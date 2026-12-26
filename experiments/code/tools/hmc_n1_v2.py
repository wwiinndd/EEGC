#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_n1_v2.py — HMC 5 类 / N1：train-only patient 5 折（用 exp106 特征缓存）。

变化 vs exp088/096：
- ±1 / ±2 上下文；
- 相对频带功率（每导去总功率）+ 被试内 z-score（只用该被试无标签 epoch，transductive）；
- 5 类 OOF class-weight 调权（只在 train 上）；
- N1 二分类阈值在 OOF 上调。
test 不动；所有选择都在 train-patient 5 折内完成。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0))


def met5(y, p):
    return {'ba': float(balanced_accuracy_score(y, p)), 'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'recall': [float(recall_score(y, p, labels=[k], average='macro')) for k in range(5)]}


def ctx_feats(F, ep, subj, span):
    """F: (n, d) 按被试内时间顺序；ep: epoch 序号；subj: 被试代码。"""
    out = [F]
    n = len(F)
    for s in (-span, span):
        ii = np.arange(n) + s
        bad = (ii < 0) | (ii >= n)
        ii = np.clip(ii, 0, n - 1)
        # 只在被试内相邻 epoch 有效（epoch 序号差 == s）
        ok = (subj[ii] == subj) & (np.abs(ep[ii] - ep) == span) & ~bad
        ii = np.where(ok, ii, np.arange(n))
        out.append(F[ii])
    return np.concatenate(out, axis=1)


def rel_power(F):
    """F 列 0..19 = 4ch×5band log 功率；每导减该导 5 频带均值 = 相对频带功率。"""
    B = F[:, :20].reshape(len(F), 4, 5)
    rel = (B - B.mean(2, keepdims=True)).reshape(len(F), -1)
    return rel


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='runs/exp106-hmc-featcache-20261113/hmc_features.npz')
    ap.add_argument('--meta', default='runs/exp106-hmc-featcache-20261113/hmc_features.json')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    d = np.load(args.features)
    X, y, subj, ep = d['X'], d['y'], d['subj'], d['epoch']
    subs = list(d['subjects'])
    meta = json.load(open(args.meta, encoding='utf-8'))
    tr_subs = set(meta['train_subjects'])
    codes = {s: i for i, s in enumerate(subs)}
    tr_mask = np.isin(subj, [codes[s] for s in tr_subs])
    Xtr, ytr, str_, eptr = X[tr_mask], y[tr_mask], subj[tr_mask], ep[tr_mask]
    print('train epochs', len(ytr), 'patients', len(np.unique(str_)), 'test untouched', flush=True)

    # 被试内 z-score（无标签，transductive；只用该被试自身 epoch）
    Xz = Xtr.copy()
    for s in np.unique(str_):
        m = str_ == s
        mu = Xz[m].mean(0); sd = Xz[m].std(0) + 1e-6
        Xz[m] = (Xz[m] - mu) / sd
    rel = rel_power(Xtr)

    variants = {
        'ctx1': ctx_feats(Xtr, eptr, str_, 1),
        'ctx2': ctx_feats(Xtr, eptr, str_, 2),
        'ctx1_z': ctx_feats(Xz, eptr, str_, 1),
        'ctx1_rel': np.concatenate([ctx_feats(Xtr, eptr, str_, 1), rel], axis=1),
    }
    results = {}
    rng = np.random.default_rng(20261113)
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(ytr)), ytr, str_))
    for name, V in variants.items():
        for kind in ('logreg', 'lda'):
            oof = np.zeros((len(ytr), 5))
            for a, b in folds:
                m = clf(kind); m.fit(V[a], ytr[a]); oof[b] = m.predict_proba(V[b])
            base = met5(ytr, oof.argmax(1))
            # 5 类 class-weight 调权（OOF 上）
            best = (base['ba'], np.ones(5))
            for _ in range(500):
                w = np.exp(rng.normal(0, 0.4, 5)); w /= w.mean()
                ba = balanced_accuracy_score(ytr, (oof * w).argmax(1))
                if ba > best[0]:
                    best = (ba, w)
            results[f'{name}_{kind}'] = {'oof': base, 'oof_ba_tuned': float(best[0]),
                                         'weights': [float(x) for x in best[1]],
                                         'n1_recall_tuned': float(recall_score(ytr, (oof * best[1]).argmax(1), labels=[1], average='macro'))}
            np.save(Path(args.out) / f'oof5_{name}_{kind}.npy', oof.astype(np.float32))
            print(f'{name}_{kind} base {base["ba"]:.4f} n1 {base["recall"][1]:.4f} tuned {best[0]:.4f}', flush=True)

    # N1 二分类（ctx1 logreg）+ 阈值
    n1 = (ytr == 1).astype(int)
    V = variants['ctx1']
    oof = np.zeros(len(ytr))
    for a, b in folds:
        m = clf('logreg'); m.fit(V[a], n1[a]); oof[b] = m.predict_proba(V[b])[:, 1]
    auc = roc_auc_score(n1, oof)
    best = (0.5, 0.5)
    for t in np.arange(0.30, 0.71, 0.01):
        ba = balanced_accuracy_score(n1, (oof >= t).astype(int))
        if ba > best[0]:
            best = (ba, t)
    results['n1_ctx1_logreg'] = {'auc': float(auc), 'ba@0.5': float(balanced_accuracy_score(n1, (oof >= .5).astype(int))),
                                 'ba_tuned': float(best[0]), 'thr': float(best[1])}
    np.save(Path(args.out) / 'oof_n1_ctx1.npy', oof.astype(np.float32))
    print('n1 auc', round(auc, 4), 'ba@.5', round(results['n1_ctx1_logreg']['ba@0.5'], 4), 'tuned', round(best[0], 4), 'thr', best[1], flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    outd = {'schema': 'hmc_n1_v2/v1', 'n_epochs': int(len(ytr)), 'patients': int(len(np.unique(str_))),
            'cv': 'train patients only, patient 5-fold; test untouched', 'results': results}
    (out / 'hmc_n1_v2.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
