#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_csbrain_protocol.py — BCIC-IV-2a 按 CSBrain/CBraMod 协议重切（**dev-only**）。

协议（2026-11-14 核对，见 notes/preregistration-5datasets-2026-11-14.md §1）：
  - 通道：22 EEG（本地 X.npy 已是 22 导，原始 25 含 3 EOG）；
  - 逐 trial 去均值 → 0.3–40 Hz 带通（CBraMod：butter 5 阶；本脚本用零相位 sosfiltfilt，
    与他们的因果 lfilter 有边缘差异，记录在笔记）；
  - 取 [2,6] s：本地 X 已是该段（1,001 采样 @250 Hz）→ 取前 1,000 → **重采样 800（4 s @200 Hz）**；
  - **删 96 trial**：subject 4 / session 1test / run 0–1（CBraMod 旧脚本只跑 j=3..6 → 少 2 个 run × 48）
    → 总 5,184 − 96 = **5,088**（与 CSBrain 正文一致）；
  - split：train A01–A05 / val A06–A07 / **test A08–A09（本脚本绝不读取/评估）**；
  - 主口径 **不用 EA**（EA 是我们旧管线的 transductive 做法，另列）。

本脚本只做 dev：train（A01–A05）内 LOSO + val（A06–A07）报告（报不选）。

用法：
    uv run --extra science python tools/bcic2a_csbrain_protocol.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample, sosfiltfilt, welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path('/home/argonaut/DataDisk/Action/BNCI2014_001')
FS_SRC = 250.0
FS = 200.0
BANDS = [('delta', 1.0, 4.0), ('theta', 4.0, 8.0), ('alpha', 8.0, 13.0),
         ('beta', 13.0, 30.0), ('gamma', 30.0, 40.0)]
CLASSES = ['feet', 'left_hand', 'right_hand', 'tongue']
TRAIN = ['1', '2', '3', '4', '5']
VAL = ['6', '7']
TEST = ['8', '9']          # 禁止读取
DROP = {('4', '1test', '0'), ('4', '1test', '1')}   # CBraMod 旧脚本丢的 96 trial


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = np.load(BASE / 'X.npy').astype(np.float64)          # (5184, 22, 1001)
    y = np.load(BASE / 'labels.npy')
    with open(BASE / 'meta.csv') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(X) == 5184
    subj = np.array([r['subject'] for r in rows])
    sess = np.array([r['session'] for r in rows])
    run = np.array([r['run'] for r in rows])
    keep = np.array([(s, ss, rr) not in DROP for s, ss, rr in zip(subj, sess, run)])
    # 只保留 train+val 被试：test（A08–A09）不进入特征构建，避免任何 test 接触
    keep &= np.isin(subj, TRAIN + VAL)
    yv = np.array([CLASSES.index(v) for v in y])
    return X[keep], yv[keep], subj[keep], sess[keep], run[keep]


def preprocess(X: np.ndarray) -> np.ndarray:
    """(n,22,1001) → (n,22,800)：去均值 → 0.3–40 Hz → 取前 1000 → 重采样 800。"""
    X = X - X.mean(axis=-1, keepdims=True)
    sos = butter(5, [0.3, 40.0], btype='bandpass', fs=FS_SRC, output='sos')
    X = sosfiltfilt(sos, X, axis=-1)
    X = X[:, :, :1000]
    return resample(X, 800, axis=-1)


def tangent(covs: np.ndarray) -> np.ndarray:
    n, ch, _ = covs.shape
    iu = np.triu_indices(ch)
    w = np.full(len(iu[0]), np.sqrt(2.0))
    w[iu[0] == iu[1]] = 1.0
    out = np.empty((n, len(iu[0])))
    for i in range(n):
        ev, evec = np.linalg.eigh(covs[i])
        out[i] = ((evec * np.log(np.maximum(ev, 1e-12))) @ evec.T)[iu] * w
    return out


def block_cov(x: np.ndarray) -> np.ndarray:
    n, ch, t = x.shape
    z = x - x.mean(axis=-1, keepdims=True)
    covs = np.einsum('nct,ndt->ncd', z, z) / (t - 1)
    reg = 1e-6 * np.maximum(np.trace(covs, axis1=1, axis2=2) / ch, 1e-20)
    return covs + reg[:, None, None] * np.eye(ch)[None]


def features(X: np.ndarray) -> dict[str, np.ndarray]:
    f, pxx = welch(X, fs=FS, nperseg=200, noverlap=100, axis=-1)
    bp = np.empty((X.shape[0], len(BANDS), X.shape[1]))
    for b, (_, lo, hi) in enumerate(BANDS):
        m = (f >= lo) & (f < hi)
        bp[:, b, :] = pxx[:, :, m].sum(axis=-1)
    bp = np.log10(np.maximum(bp, 1e-20)).transpose(0, 2, 1).reshape(X.shape[0], -1)
    tans = []
    for _, lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype='bandpass', fs=FS, output='sos')
        fw = sosfiltfilt(sos, X, axis=-1)
        tans.append(tangent(block_cov(fw)))
    tan = np.concatenate(tans, axis=1)
    return {'bp110': bp, 'tan5': tan, 'bp_tan': np.concatenate([bp, tan], axis=1)}


def metrics(y, p) -> dict:
    return {
        'n': int(len(y)),
        'ba': float(balanced_accuracy_score(y, p)),
        'kappa': float(cohen_kappa_score(y, p)),
        'weighted_f1': float(f1_score(y, p, average='weighted')),
        'recall_per_class': [float(recall_score(y, p, labels=[k], average='macro', zero_division=0))
                             for k in range(4)],
        'confusion': confusion_matrix(y, p, labels=list(range(4))).tolist(),
    }


def clf(kind):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(),
                         ExtraTreesClassifier(n_estimators=300, random_state=20261113, n_jobs=-1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--recompute', action='store_true')
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cache = out / 'features_csbrain.npz'
    if cache.exists() and not args.recompute:
        d = np.load(cache)
        F = {k[2:]: d[k] for k in d.files if k.startswith('X_')}
        y, subj = d['y'], d['subj']
        print('loaded cache', cache, flush=True)
    else:
        X, y, subj, sess, run = load()
        assert not set(subj.tolist()) & set(TEST), 'test subjects loaded!'
        Xp = preprocess(X)
        F = features(Xp)
        np.savez_compressed(cache, y=y, subj=subj,
                            **{f'X_{k}': v for k, v in F.items()})
        print(f'features built: {X.shape} -> {Xp.shape}; dims '
              f'{ {k: v.shape for k, v in F.items()} }', flush=True)

    tr_mask = np.isin(subj, TRAIN)
    va_mask = np.isin(subj, VAL)
    assert not (np.isin(subj, TEST)).any()
    res = {'scope': f'train {TRAIN} ({int(tr_mask.sum())} trials), val {VAL} ({int(va_mask.sum())}); test {TEST} NOT loaded',
           'protocol': 'CSBrain/CBraMod: 22ch, demean, 0.3-40 Hz, [2,6] s -> 800 @200 Hz, no EA',
           'dropped_trials': 96, 'folds': {}, 'val': {}}
    for fname, feats in F.items():
        for mname in (['logreg', 'lda', 'et'] if fname == 'bp110' else ['logreg', 'lda']):
            # --- train 内 LOSO（按被试留一）---
            probs = np.zeros((int(tr_mask.sum()), 4))
            trues = y[tr_mask]
            for s in TRAIN:
                te = subj[tr_mask] == s
                m = clf(mname).fit(feats[tr_mask][~te], trues[~te])
                probs[te] = m.predict_proba(feats[tr_mask][te])
            pooled = metrics(trues, probs.argmax(axis=1))
            per_subj = {s: float(balanced_accuracy_score(
                trues[subj[tr_mask] == s], probs[te_idx].argmax(axis=1)))
                for s in TRAIN for te_idx in [subj[tr_mask] == s]}
            # --- val 报告（不参与选择）---
            m = clf(mname).fit(feats[tr_mask], y[tr_mask])
            pv = m.predict_proba(feats[va_mask])
            res['folds'][f'{fname}_{mname}'] = {'pooled_loso': pooled, 'per_subject_ba': per_subj}
            res['val'][f'{fname}_{mname}'] = metrics(y[va_mask], pv.argmax(axis=1))
            print(f'{fname}+{mname}: LOSO BA {pooled["ba"]:.4f} | val BA '
                  f'{res["val"][f"{fname}_{mname}"]["ba"]:.4f}', flush=True)

    best = max(res['folds'].items(), key=lambda kv: kv[1]['pooled_loso']['ba'])
    res['selected_by_train_loso'] = {'config': best[0], 'train_loso_ba': best[1]['pooled_loso']['ba'],
                                     'val_ba_after_selection': res['val'][best[0]]['ba']}
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'bcic_csbrain_dev.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected_by_train_loso'],
                      'n_train': int(tr_mask.sum()), 'n_val': int(va_mask.sum()),
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
