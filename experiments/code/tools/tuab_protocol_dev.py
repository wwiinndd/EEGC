#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuab_protocol_dev.py — TUAB 同协议（16 双极 / 10 s / 200 Hz）**dev-only** 基线。

数据：`runs/exp154-tuab-rewindow-20261114/features_tuab.npz`（409,083 窗 × 128 维）。
只用 **train（2,192 files / 299,413 窗）** 与 **val（522 files / 72,725 窗）**；
**test（276 files / 36,945 窗）从不索引**（掩码 + 断言）。

评估单位：**recording 级**（该 recording 全部窗概率均值 → argmax）为主（TUAB 官方口径），
window 级只作参考。5 折按**患者**分组（train 内）。

用法：uv run --extra science python tools/tuab_protocol_dev.py --cache <npz> --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def clf(kind):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=1000, C=0.5, class_weight='balanced'))
    if kind == 'hgb':
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                              class_weight='balanced', random_state=20261114)
    return ExtraTreesClassifier(n_estimators=300, max_features='sqrt', min_samples_leaf=2,
                                class_weight='balanced_subsample', n_jobs=-1,
                                random_state=20261114)


def rec_level(file_idx_play, prob_play, y_file):
    """按 recording 聚合（窗概率均值）→ recording 级指标。"""
    ids = np.unique(file_idx_play)
    pred = np.zeros(len(ids), dtype=int)
    score = np.zeros(len(ids))
    for k, fid in enumerate(ids):
        p = prob_play[file_idx_play == fid].mean()
        score[k] = p
        pred[k] = int(p > 0.5)
    return {
        'n_recordings': int(len(ids)),
        'ba': float(balanced_accuracy_score(y_file, pred)),
        'auc': float(roc_auc_score(y_file, score)) if len(set(y_file.tolist())) > 1 else None,
        'kappa': float(cohen_kappa_score(y_file, pred)),
        'weighted_f1': float(f1_score(y_file, pred, average='weighted')),
        'recall': [float(recall_score(y_file, pred, labels=[k], average='macro', zero_division=0))
                   for k in (0, 1)],
        'confusion': confusion_matrix(y_file, pred, labels=[0, 1]).tolist(),
    }


def win_level(y, p):
    return {'n': int(len(y)), 'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = np.load(args.cache)
    X = np.concatenate([d['X_bp80'], d['X_se16'], d['X_slope16'], d['X_tot16']], axis=1)
    y = d['y'].astype(int)
    fidx = d['file_idx'].astype(int)
    fsplit = np.array([str(s) for s in d['file_split']])
    fpat = np.array([str(p) for p in d['file_patients']])
    flab = np.array([0 if str(v) == 'normal' else 1 for v in d['file_labels']])

    win_split = fsplit[fidx]
    tr = win_split == 'train'
    va = win_split == 'val'
    assert not (win_split[tr | va] == 'test').any()
    assert int((win_split == 'test').sum()) == 36945
    print(f'train {tr.sum()} windows / val {va.sum()}; test 36945 rows exist but never indexed',
          flush=True)

    feats = {'bp80': slice(0, 80), 'bp80_shape': slice(0, 112), 'all128': slice(0, 128)}
    plan = [('bp80', ['logreg']), ('bp80_shape', ['logreg']),
            ('all128', ['logreg', 'hgb', 'et'])]
    if args.quick:
        plan = [('bp80_shape', ['logreg'])]

    groups = fpat[fidx][tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), y[tr], groups=groups))
    res = {'scope': 'train 2192 files / val 522 files; test 276 files never indexed',
           'eval_unit': 'recording-level primary (mean window prob), window-level secondary',
           'oof': {}, 'val': {}, 'elapsed_s': None}

    for fname, models in plan:
        sl = feats[fname]
        Xf = X[:, sl]
        for mname in models:
            prob = np.zeros(int(tr.sum()))
            for k, (ti, vi) in enumerate(splits):
                m = clf(mname).fit(Xf[tr][ti], y[tr][ti])
                prob[vi] = m.predict_proba(Xf[tr][vi])[:, 1]
                print(f'  {fname}+{mname} fold{k} done', flush=True)
            fids = fidx[tr]
            uniq = np.unique(fids)
            y_file = np.array([flab[u] for u in uniq])   # np.unique 排序后与 rec_level 的 ids 顺序一致
            rl = rec_level(fids, prob, y_file)
            rl['window'] = win_level(y[tr], (prob > .5).astype(int))
            res['oof'][f'{fname}_{mname}'] = rl
            print(f'{fname}+{mname}: OOF recording BA {rl["ba"]:.4f} (window '
                  f'{rl["window"]["ba"]:.4f})', flush=True)

    best = max(res['oof'].items(), key=lambda kv: kv[1]['ba'])
    res['selected'] = {'config': best[0], 'oof_recording_ba': best[1]['ba'],
                       'oof_window_ba': best[1]['window']['ba']}
    fname, mname = best[0].rsplit('_', 1)
    m = clf(mname).fit(X[:, feats[fname]][tr], y[tr])
    pv = m.predict_proba(X[:, feats[fname]][va])[:, 1]
    fids = fidx[va]
    uniq = np.unique(fids)
    y_file = np.array([flab[u] for u in uniq])
    res['val'][best[0]] = rec_level(fids, pv, y_file)
    res['val'][best[0]]['window'] = win_level(y[va], (pv > .5).astype(int))
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'tuab_dev.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected'],
                      'val_recording_ba': res['val'][best[0]]['ba'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
