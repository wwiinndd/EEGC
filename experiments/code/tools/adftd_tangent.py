#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_tangent.py — ADFTD 3 类：分频带协方差 + Riemannian 切空间（TDBrain 配方迁移）。

数据：88 被试，eyes-closed 静息 19 导 500 Hz，约 600 s；标签 A/C/F。
做法：
- 每人切 10 s 段（最多 60 段）；每段算 5 频带协方差 + 宽频协方差；
- 每折用训练被试的段估 Riemann 均值 → 切空间向量；被试特征 = 段切空间向量的均值；
- 分类器 logreg / LDA；训练内被试分组 4 折选 plan；test 一次（test 已被 adftd_rf 用过 → 开发估计）。
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tdbrain_riemann import riemann_mean, tangent_feats  # noqa: E402
from tools.adftd_rf import subjects, CH, FS, BANDS  # noqa: E402

SEG = 10.0
BANDNAMES = ['delta', 'theta', 'alpha', 'beta', 'gamma']


def seg_covs(path):
    import mne
    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose='ERROR')
    names = raw.ch_names
    idx = [names.index(c) for c in CH if c in names]
    x = raw.get_data()[idx]; x = x - x.mean(1, keepdims=True)
    n = min(60, x.shape[1] // int(SEG * FS))
    sos = {b: butter(4, [lo, hi], btype='band', fs=FS, output='sos') for b, (lo, hi) in zip(BANDNAMES, BANDS)}
    full = butter(4, [1.0, 45.0], btype='band', fs=FS, output='sos')
    covs = {b: [] for b in ['raw'] + BANDNAMES}
    for k in range(n):
        seg = x[:, k * int(SEG * FS):(k + 1) * int(SEG * FS)]
        covs['raw'].append(np.cov(sosfiltfilt(full, seg, axis=1)))
        for b in BANDNAMES:
            covs[b].append(np.cov(sosfiltfilt(sos[b], seg, axis=1)))
    return {k: np.asarray(v) for k, v in covs.items()}


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    C = 1.0 if kind == 'logreg1' else 0.5
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced', C=C))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); args = ap.parse_args(argv)
    items = subjects()
    train, test = [], []
    for g in sorted({it['group'] for it in items}):
        gs = sorted([it for it in items if it['group'] == g], key=lambda x: x['sid'])
        k = max(1, int(round(len(gs) * 0.7)))
        train += gs[:k]; test += gs[k:]
    print('subjects', len(items), 'train', len(train), 'test', len(test), flush=True)
    data = {}
    for i, it in enumerate(items):
        data[it['sid']] = seg_covs(it['path'])
        if (i + 1) % 10 == 0:
            print('read', i + 1, flush=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tr_sids = [it['sid'] for it in train]; te_sids = [it['sid'] for it in test]
    ytr = np.array([it['group'] for it in train]); yte = np.array([it['group'] for it in test])
    # 每人段的协方差矩阵堆叠，并记录段的边界
    def pack(sids):
        segs = {b: [] for b in ['raw'] + BANDNAMES}; bounds = [0]
        for sid in sids:
            n = len(data[sid]['raw'])
            for b in segs:
                segs[b].append(data[sid][b])
            bounds.append(bounds[-1] + n)
        return {b: np.concatenate(v, 0) for b, v in segs.items()}, np.array(bounds)
    Str, btr = pack(tr_sids); Ste, bte = pack(te_sids)
    # 被试级：段切空间均值
    def subj_feats(S, bounds, idx_sub, refs):
        rows = []
        for i in idx_sub:
            a, b = bounds[i], bounds[i + 1]
            v = np.concatenate([tangent_feats(S[bd][a:b], refs[bd]) for bd in BANDNAMES], axis=1)
            rows.append(v.mean(0))
        return np.asarray(rows)
    folds = list(GroupKFold(n_splits=4).split(np.zeros(len(tr_sids)), ytr, np.asarray(tr_sids)))
    oof = {(p, k): np.zeros((len(tr_sids), 3)) for p in ('tan5', 'tanraw5') for k in ('logreg1', 'logreg05', 'lda')}
    for fi, (a, b) in enumerate(folds):
        refs = {}
        rs = np.random.default_rng(20261113 + fi)
        for bd in BANDNAMES:
            segs = np.concatenate([Str[bd][btr[i]:btr[i + 1]] for i in a], axis=0)
            if len(segs) > 400:
                segs = segs[rs.choice(len(segs), 400, replace=False)]
            refs[bd] = riemann_mean(segs)
        Xa = subj_feats(Str, btr, a, refs); Xb = subj_feats(Str, btr, b, refs)
        raws = np.concatenate([Str['raw'][btr[i]:btr[i + 1]] for i in a], 0)
        if len(raws) > 400:
            raws = raws[rs.choice(len(raws), 400, replace=False)]
        rawref = riemann_mean(raws)
        rows_raw = []
        for idx in (a, b):
            m = []
            for i in idx:
                m.append(tangent_feats(Str['raw'][btr[i]:btr[i + 1]], rawref).mean(0))
            rows_raw.append(np.asarray(m))
        Xra, Xrb = rows_raw
        for k in ('logreg1', 'logreg05', 'lda'):
            for p, A, B in (('tan5', Xa, Xb), ('tanraw5', np.concatenate([Xra, Xa], 1), np.concatenate([Xrb, Xb], 1))):
                c = clf(k); c.fit(A, ytr[a]); oof[(p, k)][b] = c.predict_proba(B)
        print('fold', fi + 1, flush=True)
    results = {}
    for (p, k), o in oof.items():
        results[f'{p}_{k}'] = float(balanced_accuracy_score(ytr, o.argmax(1)))
        print(f'{p}_{k}: {results[f"{p}_{k}"]:.4f}', flush=True)
    best = max(results, key=lambda x: results[x])
    print('selected', best, flush=True)
    p, k = best.rsplit('_', 1)
    rs = np.random.default_rng(20261113)
    refs = {}
    for bd in BANDNAMES:
        segs = np.concatenate([Str[bd][btr[i]:btr[i + 1]] for i in range(len(tr_sids))], 0)
        if len(segs) > 400:
            segs = segs[rs.choice(len(segs), 400, replace=False)]
        refs[bd] = riemann_mean(segs)
    A = subj_feats(Str, btr, np.arange(len(tr_sids)), refs)
    B = subj_feats(Ste, bte, np.arange(len(te_sids)), refs)
    if p == 'tanraw5':
        rawref = riemann_mean(np.concatenate([Str['raw'][btr[i]:btr[i + 1]] for i in range(len(tr_sids))], 0))
        Xra = np.asarray([tangent_feats(Str['raw'][btr[i]:btr[i + 1]], rawref).mean(0) for i in range(len(tr_sids))])
        Xrb = np.asarray([tangent_feats(Ste['raw'][bte[i]:bte[i + 1]], rawref).mean(0) for i in range(len(te_sids))])
        A = np.concatenate([Xra, A], 1); B = np.concatenate([Xrb, B], 1)
    c = clf(k); c.fit(A, ytr)
    pred = c.predict(B)
    outd = {'schema': 'adftd_tangent/v1', 'n': len(items), 'train': len(train), 'test': len(test),
            'selected': best, 'oof': results,
            'test': {'ba': float(balanced_accuracy_score(yte, pred)),
                     'kappa': float(cohen_kappa_score(yte, pred)),
                     'weighted_f1': float(f1_score(yte, pred, average='weighted'))},
            'note': 'band covariance tangent per 10s segment, subject = mean tangent; plan chosen on train-subject CV; test once (development, test used by adftd_rf before)'}
    (out / 'adftd_tangent.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(outd['test'], flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
