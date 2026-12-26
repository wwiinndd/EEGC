#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_protocol_dev.py — TUEV 同协议（BIOT/LaBraM 5 s）**dev-only** 基线。

数据：`runs/exp143-tuev-biot-rewindow-20261114/features_biot5s.npz`（112,237 窗 × 128 维）。
只用 **train（286 文件 / 68,270 窗）** 与 **val（73 文件 / 15,662 窗）**；
**test（158 文件 / 28,305 窗）不参与任何 fit 或 predict**（脚本显式掩码 + 断言）。

流程（预注册 §3）：train 内 5 折（按**文件前缀**分组）→ 报告 OOF；val 只在选型完后报一次。
特征组合：bp80 / bp80+shape32 / all128；模型：logreg / HistGB / ExtraTrees。

用法：uv run --extra science python tools/tuev_protocol_dev.py --cache <npz> --out runs/<rid>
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
                             confusion_matrix, f1_score, recall_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ['spsw', 'gped', 'pled', 'eyem', 'artf', 'bckg']
LABELS = list(range(1, 7))   # `.rec` 标签是 1..6（不是 0..5）


def metrics(y, p):
    return {
        'n': int(len(y)),
        'ba': float(balanced_accuracy_score(y, p)),
        'kappa': float(cohen_kappa_score(y, p)),
        'weighted_f1': float(f1_score(y, p, average='weighted')),
        'macro_f1': float(f1_score(y, p, average='macro')),
        'recall_per_class': {c: float(recall_score(y, p, labels=[k], average='macro', zero_division=0))
                             for c, k in zip(CLASSES, LABELS)},
        'confusion': confusion_matrix(y, p, labels=LABELS).tolist(),
    }


def clf(kind):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, C=0.5, class_weight='balanced',
                                                n_jobs=-1))
    if kind == 'hgb':
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                              max_leaf_nodes=63, class_weight='balanced',
                                              random_state=20261114)
    return ExtraTreesClassifier(n_estimators=300, max_features='sqrt', min_samples_leaf=2,
                                class_weight='balanced_subsample', n_jobs=-1,
                                random_state=20261114)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = np.load(args.cache)
    y = d['y'].astype(int)
    fidx = d['file_idx'].astype(int)
    fsplits = np.array([str(s) for s in d['file_splits']])
    prefixes = np.array([str(p) for p in d['file_prefixes']])
    X = np.concatenate([d['X_bp80'], d['X_se16'], d['X_slope16'], d['X_tot16']], axis=1)

    win_split = fsplits[fidx]
    tr = win_split == 'train'
    va = win_split == 'val'
    play = tr | va
    assert not (win_split[play] == 'test').any(), 'test rows in play set!'
    assert int((win_split == 'test').sum()) == 28305, (win_split == 'test').sum()
    print(f'train {tr.sum()} windows / val {va.sum()} windows; '
          f'test {(win_split == "test").sum()} windows exist but are NEVER indexed', flush=True)

    groups = prefixes[fidx]
    feats = {
        'bp80': slice(0, 80),
        'bp80_shape': slice(0, 112),
        'all128': slice(0, 128),
    }
    models = ['logreg', 'hgb', 'et'] if not args.quick else ['logreg']
    res = {'scope': 'train 286 files / val 73 files; test 158 files NOT used',
           'oof': {}, 'val': {}, 'elapsed_s': None}

    # 固定 5 折，所有配置共用（按前缀分组，保证同一前缀不跨折）
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(np.zeros(int(tr.sum())), y[tr], groups=groups[tr]))
    for fname, sl in feats.items():
        Xf = X[:, sl]
        for mname in models:
            oof = np.zeros(int(tr.sum()), dtype=int)
            for k, (ti, vi) in enumerate(splits):
                m = clf(mname)
                m.fit(Xf[tr][ti], y[tr][ti])
                oof[vi] = m.predict(Xf[tr][vi])
                print(f'  {fname}+{mname} fold{k}: BA '
                      f'{balanced_accuracy_score(y[tr][vi], oof[vi]):.4f}', flush=True)
            res['oof'][f'{fname}_{mname}'] = metrics(y[tr], oof)
            print(f'{fname}+{mname} OOF BA {res["oof"][f"{fname}_{mname}"]["ba"]:.4f}', flush=True)

    best = max(res['oof'].items(), key=lambda kv: kv[1]['ba'])
    res['selected_by_train_oof'] = {'config': best[0], 'oof_ba': best[1]['ba']}
    fname, mname = best[0].rsplit('_', 1)
    m = clf(mname)
    m.fit(X[:, feats[fname]][tr], y[tr])
    pv = m.predict(X[:, feats[fname]][va])
    res['val'] = {best[0]: metrics(y[va], pv)}
    print(f'val {best[0]}: BA {res["val"][best[0]]["ba"]:.4f}', flush=True)

    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'tuev_dev.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected_by_train_oof'],
                      'val_ba': res['val'][best[0]]['ba'],
                      'spsw_recall': res['oof'][best[0]]['recall_per_class']['spsw'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
