#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_official.py — TDBrain 官方口径：MDD vs non-MDD（1036 例；新任务，eval 首次）。

官方 Brainclinics TDBRAIN Challenge 诊断 track 的定义是 MDD vs non-MDD（metric BA，阈值 >70%）；
本脚本用与 EXP-100 相同的表示（5 频带协方差切空间 + Welch bandpower + logreg），
只把标签换成 MDD vs non-MDD。split 是新任务的固定 70/30（seed 20261113，分层），
所以 **eval 是这个任务的第一次也是唯一一次**。
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import mne
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tdbrain_riemann import riemann_mean, tangent_feats, CH  # noqa: E402

BASE = Path('/home/argonaut/DataDisk/TDBRAIN_Dataset_V3_1_Encr/TDBRAIN_Dataset_V3_1')
FS = 500.0
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 45)}
TAN5 = list(BANDS)


def feats(path):
    raw = mne.io.read_raw_bdf(str(path), preload=True, verbose='ERROR')
    names = raw.ch_names
    idx = [names.index(c) for c in CH if c in names]
    x = raw.get_data()[idx]; x = x - x.mean(1, keepdims=True)
    f, p = welch(x, fs=FS, nperseg=1024, noverlap=512, axis=-1)
    bp = np.stack([np.log10(p[:, (f >= lo) & (f < hi)].mean(1) + 1e-12) for lo, hi in BANDS.values()]).reshape(-1)
    covs = {}
    sos = butter(4, [BANDS['delta'][0], BANDS['gamma'][1]], btype='band', fs=FS, output='sos')
    xa = sosfiltfilt(sos, x, axis=1); covs['raw'] = np.cov(xa)
    for b, (lo, hi) in BANDS.items():
        sos = butter(4, [lo, hi], btype='band', fs=FS, output='sos')
        covs[b] = np.cov(sosfiltfilt(sos, x, axis=1))
    return bp, covs


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    C = 1.0 if kind == 'logreg1' else 0.5
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=C))


def met(y, p, proba):
    return {'ba': float(balanced_accuracy_score(y, p)), 'auc': float(roc_auc_score(y, proba)),
            'kappa': float(cohen_kappa_score(y, p)), 'weighted_f1': float(f1_score(y, p, average='weighted'))}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); args = ap.parse_args(argv)
    rows = list(csv.DictReader(open('data/imports/tdbrain/participants.csv', encoding='utf-8')))
    data, seen = [], set()
    for r in rows:
        ind = r['indication'].strip().upper()
        if ind in ('', 'NAN', 'UNKNOWN'):
            continue
        sid = r['TDBRAIN_ID']; d = BASE / sid / 'ses-1' / 'eeg'
        fs = list(d.glob('*_task-restEC_eeg.bdf')) if d.is_dir() else []
        if not fs or sid in seen:
            continue
        seen.add(sid); data.append({'sid': sid, 'y': 1 if ind == 'MDD' else 0, 'path': fs[0]})
    y = np.array([d['y'] for d in data]); ids = np.array([d['sid'] for d in data])
    print('n', len(data), 'MDD', int(y.sum()), 'nonMDD', int((1 - y).sum()), flush=True)
    tr, te = train_test_split(np.arange(len(data)), test_size=.3, stratify=y, random_state=20261113)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    covs = {b: [] for b in ['raw'] + TAN5}; bp = []
    for i, d in enumerate(data):
        b, c = feats(d['path']); bp.append(b)
        for k in covs:
            covs[k].append(c[k])
        if (i + 1) % 100 == 0:
            print('read', i + 1, flush=True)
    bp = np.asarray(bp)
    covs = {k: np.asarray(v) for k, v in covs.items()}
    np.savez_compressed(out / 'features.npz', y=y, ids=ids, tr=tr, te=te, bp=bp,
                        **{b: covs[b].astype(np.float32) for b in covs})
    ytr = y[tr]
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(tr)), ytr, ids[tr]))
    plans = ['bp', 'tan5', 'tan5_bp']
    kinds = ['logreg1', 'logreg05', 'lda']
    oof = {(p, k): np.zeros((len(tr), 2)) for p in plans for k in kinds}
    for fi, (a, b) in enumerate(folds):
        ia, ib = tr[a], tr[b]
        refs = {band: riemann_mean(covs[band][ia]) for band in TAN5}
        T = {band: (tangent_feats(covs[band][ia], refs[band]), tangent_feats(covs[band][ib], refs[band])) for band in TAN5}
        Xa = {'bp': bp[ia], 'tan5': np.concatenate([T[band][0] for band in TAN5], 1),
              'tan5_bp': np.concatenate([T[band][0] for band in TAN5] + [bp[ia]], 1)}
        Xb = {'bp': bp[ib], 'tan5': np.concatenate([T[band][1] for band in TAN5], 1),
              'tan5_bp': np.concatenate([T[band][1] for band in TAN5] + [bp[ib]], 1)}
        for p in plans:
            for k in kinds:
                m = clf(k); m.fit(Xa[p], ytr[a]); oof[(p, k)][b] = m.predict_proba(Xb[p])
        print('fold', fi + 1, flush=True)
    results = {}
    for (p, k), o in oof.items():
        results[f'{p}_{k}'] = {'oof_ba': float(balanced_accuracy_score(ytr, o.argmax(1))),
                               'oof_auc': float(roc_auc_score(ytr, o[:, 1]))}
        print(f'{p}_{k} oof_ba {results[f"{p}_{k}"]["oof_ba"]:.4f}', flush=True)
    best = max(results, key=lambda k: results[k]['oof_ba'])
    print('selected', best, flush=True)
    p, k = best.rsplit('_', 1)
    refs = {band: riemann_mean(covs[band][tr]) for band in TAN5}
    Ta = {band: tangent_feats(covs[band][tr], refs[band]) for band in TAN5}
    Tb = {band: tangent_feats(covs[band][te], refs[band]) for band in TAN5}
    A = {'bp': bp[tr], 'tan5': np.concatenate([Ta[b] for b in TAN5], 1),
         'tan5_bp': np.concatenate([Ta[b] for b in TAN5] + [bp[tr]], 1)}[p]
    B = {'bp': bp[te], 'tan5': np.concatenate([Tb[b] for b in TAN5], 1),
         'tan5_bp': np.concatenate([Tb[b] for b in TAN5] + [bp[te]], 1)}[p]
    m = clf(k); m.fit(A, y[tr]); proba = m.predict_proba(B)
    outd = {'schema': 'tdbrain_official/v1', 'task': 'MDD vs non-MDD (official challenge definition)',
            'n': len(data), 'mdd': int(y.sum()), 'nonmdd': int((1 - y).sum()),
            'n_train': int(len(tr)), 'n_eval': int(len(te)), 'selected': best, 'oof': results,
            'eval': met(y[te], proba.argmax(1), proba[:, 1]),
            'note': 'first and only eval for this task; plan chosen on train OOF only'}
    (out / 'tdbrain_official.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(outd['eval'], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
