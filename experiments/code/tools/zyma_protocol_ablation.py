#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_protocol_ablation.py — 只换「预处理/窗口」不换划分/模型：Zyma dev 被试 00–25 上
旧协议（首次 60 s、500 Hz、2 s 窗 hop 1 s）vs NeuroLM 协议（末次 60 s、200 Hz、4 s 窗 hop 2 s）。

目的：回答「我们的旧零样本数字有多少来自切片位置/窗长」。
**不读 test（被试 31–35）**；只用 exp133 的缓存（缓存里有 36 被试，本脚本只取 0–25）。

用法：
    uv run --extra science python tools/zyma_protocol_ablation.py \
        --cache-old runs/exp133-zyma-workload-20261113/features.npz \
        --cache-new runs/exp142-zyma-neurolm-protocol-20261114/features_neurolm.npz \
        --out runs/exp142-zyma-neurolm-protocol-20261114/protocol_ablation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRAIN = list(range(0, 26))
NW_OLD = 59      # 2 s 窗 hop 1 s，前 60 s
NW_NEW = 29      # 4 s 窗 hop 2 s，末 60 s


def clf(kind):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))
    return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))


def load_old(path: Path):
    d = np.load(path)
    names = [k[2:] for k in d.files if k.startswith('X_')]
    per = {}
    start = 0
    for fn in [str(x) for x in d['file_names']]:
        stem = Path(fn).stem
        subj, cond = int(stem.split('_')[0].replace('Subject', '')), int(stem.split('_')[1])
        if subj in TRAIN:
            per[(subj, cond)] = {n: d['X_' + n][start:start + NW_OLD] for n in names}
        start += NW_OLD
    return per


def load_new(path: Path):
    d = np.load(path)
    names = [k[2:] for k in d.files if k.startswith('X_')]
    per = {}
    start = 0
    for fn in [str(x) for x in d['file_names']]:
        stem = Path(fn).stem
        subj, cond = int(stem.split('_')[0].replace('Subject', '')), int(stem.split('_')[1])
        per[(subj, cond)] = {n: d['X_' + n][start:start + NW_NEW] for n in names}
        start += NW_NEW
    return per


def run(per, feats, model, nw):
    keys = [(s, c) for s in TRAIN for c in (1, 2)]
    feats_ok = [f for f in feats if f in per[keys[0]]]
    out = {}
    for feat in feats_ok:
        X = np.concatenate([per[k][feat] for k in keys])
        file_y = np.array([0 if c == 1 else 1 for (_, c) in keys])
        win_y = np.repeat(file_y, nw)
        owner = np.repeat(np.arange(len(keys)), nw)
        prob = np.zeros(len(win_y))
        for s in TRAIN:
            tidx = [i for i, k in enumerate(keys) if k[0] == s]
            te = np.isin(owner, tidx)
            m = clf(model).fit(X[~te], win_y[~te])
            prob[te] = m.predict_proba(X[te])[:, 1]
        fp = np.array([prob[owner == i].mean() for i in range(len(keys))])
        out[f'{feat}_{model}'] = {
            'window': {'n': int(len(win_y)),
                       'ba': float(balanced_accuracy_score(win_y, (prob > .5).astype(int))),
                       'auc': float(roc_auc_score(win_y, prob))},
            'file': {'n': int(len(file_y)),
                     'ba': float(balanced_accuracy_score(file_y, (fp > .5).astype(int))),
                     'auc': float(roc_auc_score(file_y, fp)),
                     'kappa': float(cohen_kappa_score(file_y, (fp > .5).astype(int)))},
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache-old', required=True)
    ap.add_argument('--cache-new', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    old = load_old(Path(args.cache_old))
    new = load_new(Path(args.cache_new))
    feats = ['bp95', 'tan5']
    res = {
        'scope': f'dev only: subjects {TRAIN} (test 31-35 not read)',
        'old_protocol': 'first 60 s, 500 Hz, 2 s window hop 1 s, 59 windows/file',
        'new_protocol': 'last 60 s, 200 Hz, 4 s window hop 2 s, 29 windows/file',
        'old': {m: run(old, feats, m, NW_OLD) for m in ('logreg', 'lda')},
        'new': {m: run(new, feats, m, NW_NEW) for m in ('logreg', 'lda')},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print('wrote', args.out)


if __name__ == '__main__':
    main()
