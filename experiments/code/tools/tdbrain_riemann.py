#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_riemann.py — TDBrain MDD vs healthy：Riemannian tangent + 频带比 + 校准。

协议：与 exp103 相同的 70/30 分层 split（random_state=20261113）；选择只在 train OOF，
eval 对“OOF 选中的 plan”只跑一次。CSP/Riemannian 均值只在训练折上估计。
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
BASE = Path('/home/argonaut/DataDisk/TDBRAIN_Dataset_V3_1_Encr/TDBRAIN_Dataset_V3_1')
FS = 500.0
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 45)}
CH = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC3', 'FCz', 'FC4', 'T7', 'C3', 'Cz', 'C4',
      'T8', 'CP3', 'CPz', 'CP4', 'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'Oz', 'O2']


def sym_sqrtm(A, inverse=False, eps=1e-8):
    A = (A + A.T) / 2
    w, V = eigh(A)
    w = np.clip(w, eps, None)
    w = 1.0 / np.sqrt(w) if inverse else np.sqrt(w)
    return (V * w) @ V.T


def sym_logm(A, eps=1e-10):
    A = (A + A.T) / 2
    w, V = eigh(A)
    w = np.clip(w, eps, None)
    return (V * np.log(w)) @ V.T


def riemann_mean(covs, tol=1e-7, maxiter=40):
    M = covs.mean(0)
    for _ in range(maxiter):
        Mis = sym_sqrtm(M, inverse=True)
        T = np.mean([sym_logm(Mis @ C @ Mis) for C in covs], axis=0)
        if np.linalg.norm(T) < tol:
            break
        Ms = sym_sqrtm(M)
        M = Ms @ _expm_sym(T) @ Ms
    return M


def _expm_sym(T, eps=1e-10):
    T = (T + T.T) / 2
    w, V = eigh(T)
    return (V * np.exp(w)) @ V.T


def tangent_feats(covs, ref):
    """covs: (n, ch, ch) -> (n, ch*(ch+1)/2) 用 ref 白化后的切空间向量。"""
    Ris = sym_sqrtm(ref, inverse=True)
    ch = ref.shape[0]
    iu = np.triu_indices(ch); off = iu[0] != iu[1]
    out = np.empty((len(covs), len(iu[0])))
    for i, C in enumerate(covs):
        T = sym_logm(Ris @ C @ Ris)
        v = T[iu]; v[off] *= np.sqrt(2)
        out[i] = v
    return out


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, class_weight='balanced', C=0.1))


def subject_covs(path):
    import mne
    raw = mne.io.read_raw_bdf(str(path), preload=True, verbose='ERROR')
    names = raw.ch_names
    idx = [names.index(c) for c in CH if c in names]
    x = raw.get_data()[idx]
    x = x - x.mean(1, keepdims=True)
    covs = {}
    sos_all = butter(4, [BANDS['delta'][0], BANDS['gamma'][1]], btype='band', fs=FS, output='sos')
    xa = sosfiltfilt(sos_all, x, axis=1)
    covs['raw'] = np.cov(xa)
    bands = []
    for b, (lo, hi) in BANDS.items():
        sos = butter(4, [lo, hi], btype='band', fs=FS, output='sos')
        xb = sosfiltfilt(sos, x, axis=1)
        covs[b] = np.cov(xb)
        bands.append(np.log10(np.var(xb, axis=1) + 1e-12))  # 每导 log 频带功率
    return covs, np.stack(bands, axis=0)  # (5, ch)


def met(y, p, proba):
    return {'ba': float(balanced_accuracy_score(y, p)), 'auc': float(roc_auc_score(y, proba)),
            'kappa': float(cohen_kappa_score(y, p)), 'weighted_f1': float(f1_score(y, p, average='weighted'))}


def tune_binary(y, proba, rng, n_iter=400):
    """在 OOF 上搜索类权重 + 决策阈值（等价于 p1 * w > t），返回 (ba, w, t)。"""
    best = (balanced_accuracy_score(y, proba.argmax(1)), 1.0, 0.5)
    for _ in range(n_iter):
        w = float(np.exp(rng.normal(0, 0.6)))
        q = proba[:, 1] * w / (proba[:, 1] * w + proba[:, 0])
        for t in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
            ba = balanced_accuracy_score(y, (q >= t).astype(int))
            if ba > best[0]:
                best = (ba, w, t)
    return best


def apply_tune(proba, w, t):
    q = proba[:, 1] * w / (proba[:, 1] * w + proba[:, 0])
    return (q >= t).astype(int)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); args = ap.parse_args(argv)
    rows = list(csv.DictReader(open('data/imports/tdbrain/participants.csv', encoding='utf-8')))
    data, seen = [], set()
    for r in rows:
        ind = r['indication'].strip().upper()
        if ind not in ('MDD', 'HEALTHY'):
            continue
        sid = r['TDBRAIN_ID']; d = BASE / sid / 'ses-1' / 'eeg'
        fs = list(d.glob('*_task-restEC_eeg.bdf')) if d.is_dir() else []
        if not fs or sid in seen:
            continue
        seen.add(sid); data.append({'sid': sid, 'y': 0 if ind == 'HEALTHY' else 1, 'path': fs[0]})
    y = np.array([d['y'] for d in data]); ids = np.array([d['sid'] for d in data])
    tr, te = train_test_split(np.arange(len(data)), test_size=.3, stratify=y, random_state=20261113)
    print('n', len(data), 'train', len(tr), 'eval', len(te), flush=True)

    covs = {b: [] for b in ['raw', *BANDS]}
    bp = []
    for i, d in enumerate(data):
        c, p = subject_covs(d['path'])
        for b in covs:
            covs[b].append(c[b])
        bp.append(p.reshape(-1))
        if (i + 1) % 50 == 0:
            print('read', i + 1, flush=True)
    bp = np.asarray(bp)
    for b in covs:
        covs[b] = np.asarray(covs[b])

    # 缓存（便于复跑/审计）
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'covs.npz', y=y, ids=ids, tr=tr, te=te, bp=bp,
                        **{b: covs[b].astype(np.float32) for b in covs})

    results = {}
    rng = np.random.default_rng(20261113)
    # build per-plan feature factory: function(train_idx, all_idx) -> (X_all, train_mask)
    def build(plan, fold_tr, fold_va):
        if plan == 'bp130':
            return bp[fold_tr], bp[fold_va]
        if plan == 'tan5':
            refs = {b: riemann_mean(covs[b][fold_tr]) for b in BANDS}
            xtr = np.concatenate([tangent_feats(covs[b][fold_tr], refs[b]) for b in BANDS], axis=1)
            xva = np.concatenate([tangent_feats(covs[b][fold_va], refs[b]) for b in BANDS], axis=1)
            return xtr, xva
        if plan == 'tan5_bp':
            refs = {b: riemann_mean(covs[b][fold_tr]) for b in BANDS}
            xtr = np.concatenate([tangent_feats(covs[b][fold_tr], refs[b]) for b in BANDS] + [bp[fold_tr]], axis=1)
            xva = np.concatenate([tangent_feats(covs[b][fold_va], refs[b]) for b in BANDS] + [bp[fold_va]], axis=1)
            return xtr, xva
        raise KeyError(plan)

    print('oof plans', flush=True)
    for plan in ['bp130', 'tan5', 'tan5_bp']:
        for kind in ['lda', 'logreg']:
            oof = np.zeros((len(tr), 2)); gtr = ids[tr]
            for a, b in GroupKFold(n_splits=5).split(np.zeros(len(tr)), y[tr], gtr):
                xtr, xva = build(plan, tr[a], tr[b])
                m = clf(kind); m.fit(xtr, y[tr][a]); oof[b] = m.predict_proba(xva)
            ba, w, t = tune_binary(y[tr], oof, rng)
            results[f'{plan}_{kind}'] = {'oof_ba': float(balanced_accuracy_score(y[tr], oof.argmax(1))),
                                         'oof_ba_tuned': float(ba), 'w': w, 'thr': t}
            np.save(out / f'oof_{plan}_{kind}.npy', oof)
            print(f'{plan}_{kind} oof_base={results[f"{plan}_{kind}"]["oof_ba"]:.4f} tuned={ba:.4f}', flush=True)

    best = max(results, key=lambda k: results[k]['oof_ba_tuned'])
    print('selected by train OOF:', best, flush=True)
    plan, kind = best.rsplit('_', 1)
    # eval 一次：只用选中的 plan（以及 bp130 基线做对照，均已在此前报告过）
    xtr, xte = build(plan, tr, te)
    m = clf(kind); m.fit(xtr, y[tr]); proba = m.predict_proba(xte)
    r = results[best]
    base_pred = proba.argmax(1)
    tuned_pred = apply_tune(proba, r['w'], r['thr'])
    # 未调权 baseline plan 也跑一次用于同 split 对照
    xtr0, xte0 = build('bp130', tr, te)
    m0 = clf('logreg'); m0.fit(xtr0, y[tr]); proba0 = m0.predict_proba(xte0)
    b0 = results['bp130_logreg']
    outd = {'schema': 'tdbrain_riemann/v1', 'n': len(data), 'n_train': int(len(tr)), 'n_eval': int(len(te)),
            'selected': best, 'oof': results,
            'eval_selected_base': met(y[te], base_pred, proba[:, 1]),
            'eval_selected_tuned': met(y[te], tuned_pred, proba[:, 1]),
            'eval_bp130_logreg_tuned': met(y[te], apply_tune(proba0, b0['w'], b0['thr']), proba0[:, 1]),
            'note': 'Riemannian means + tangent fit on train folds only; weights/threshold from train OOF; eval once for OOF-selected plan'}
    (out / 'tdbrain_riemann.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({k: outd[k] for k in ('selected', 'eval_selected_tuned', 'eval_bp130_logreg_tuned')},
                     ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
