#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_csbrain_split.py — 重建 CSBrain 的 HMC 划分（前 100 / 25 / 26 被试），并做 val-only 冒烟。

外部协议来源（2026-11-14 实测）：
`https://raw.githubusercontent.com/yuchen2199/CSBrain/main/preprocessing/HMC/cross_json_csbrain.py`
  - subject 文件夹 **natsorted** 后：`[:100]` train、`[100:125]` val、`[125:]` test；
  - 4 通道 `F4/C4/O2/C3`、256 Hz、30 s epoch；
  - 归一化统计只用 train。
本地：`runs/exp106-hmc-featcache-20261113/hmc_features.npz`（151 被试 / 137,243 epoch / 28 维特征 +
`subj` 索引 + `subjects` 名 SN001…），**不读 EDF、不读 test 标签做任何选择**。

本脚本产出：
  1. `split_csbrain.json`：被试→split 映射与各 split 的 epoch 数；
  2. `val_smoke.json`：**只在 val（SN101–SN125）上**的各模型指标（train=SN001–SN100）；
     **test（SN126–SN151）不预测、不评分**。

用法：
    uv run --extra science python tools/hmc_csbrain_split.py \
        --cache runs/exp106-hmc-featcache-20261113/hmc_features.npz \
        --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ['W', 'N1', 'N2', 'N3', 'R']


def metrics(y, p) -> dict:
    return {
        'n': int(len(y)),
        'ba': float(balanced_accuracy_score(y, p)),
        'kappa': float(cohen_kappa_score(y, p)),
        'weighted_f1': float(f1_score(y, p, average='weighted')),
        'recall_per_class': [float(recall_score(y, p, labels=[k], average='macro', zero_division=0))
                             for k in range(len(CLASSES))],
        'confusion': confusion_matrix(y, p, labels=list(range(len(CLASSES)))).tolist(),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    d = np.load(args.cache)
    X, y, subj = d['X'].astype(np.float64), d['y'].astype(int), d['subj'].astype(int)
    subjects = [str(s) for s in d['subjects']]
    order = sorted(subjects)  # SN001… 零填充 → 字典序 == 自然序（避免 natsort 依赖）
    assert order == sorted(subjects), 'SN 编号与字典序一致'

    split_of = {}
    for i, s in enumerate(order):
        split_of[s] = 'train' if i < 100 else ('val' if i < 125 else 'test')
    assert [split_of[s] for s in order[:100]] == ['train'] * 100
    assert [split_of[s] for s in order[100:125]] == ['val'] * 25
    assert [split_of[s] for s in order[125:]] == ['test'] * 26

    epoch_split = np.array([split_of[subjects[i]] for i in subj])
    counts = {s: int((epoch_split == s).sum()) for s in ('train', 'val', 'test')}
    subj_by_split = {s: [sname for sname in order if split_of[sname] == s]
                     for s in ('train', 'val', 'test')}

    split_doc = {
        'protocol': 'CSBrain HMC: natsorted subjects -> [:100] train / [100:125] val / [125:] test',
        'source': 'https://github.com/yuchen2199/CSBrain preprocessing/HMC/cross_json_csbrain.py',
        'channels': ['F4', 'C4', 'O2', 'C3'], 'sfreq': 256, 'epoch_s': 30,
        'n_subjects': len(order),
        'subjects': {s: split_of[s] for s in order},
        'epochs': counts,
        'class_hist_per_split': {
            s: {CLASSES[k]: int(v) for k, v in zip(*np.unique(y[epoch_split == s], return_counts=True))}
            for s in ('train', 'val', 'test')},
        'total_epochs': int(len(y)),
    }
    (out / 'split_csbrain.json').write_text(json.dumps(split_doc, indent=1, ensure_ascii=False))

    # 旧划分（seed 20261113，106/45）：从 exp106 的 json 读 train 名单，算重叠
    old_json = Path(args.cache).parent / 'hmc_features.json'
    overlap = {}
    if old_json.exists():
        oj = json.loads(old_json.read_text())
        old_train = set(oj.get('train_subjects', []))
        old_test = set(subjects) - old_train
        new_test = set(subj_by_split['test'])
        overlap = {'old_train': len(old_train), 'old_test': len(old_test),
                   'old_test_intersect_new_test': len(old_test & new_test),
                   'old_test_intersect_new_train': len(old_test & set(subj_by_split['train'])),
                   'old_train_intersect_new_test': len(old_train & new_test)}
    split_doc['old_split_overlap'] = overlap

    # ---- val-only 冒烟：train 100 被试 → val 25 被试（两种输入）--------
    tr = epoch_split == 'train'
    va = epoch_split == 'val'
    variants = {
        'eeg24_strict': '4 EEG x 5 bands + 4 total（严格对齐 CSBrain 的 F4/C4/O2/C3，无 EMG/EOG）',
        'all28_richer': '28 维（额外 EMG/EOG 4 维）→ 只能算 B 档',
    }
    models = {
        'logreg': make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced')),
        'lda': make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto')),
        'hgb': HistGradientBoostingClassifier(random_state=20261113, max_depth=None,
                                             learning_rate=0.1, max_iter=200),
    }
    res = {'scope': 'train=SN001-SN100, eval=val=SN101-SN125; test(SN126-SN151) NOT predicted',
           'n_train': int(tr.sum()), 'n_val': int(va.sum()), 'variants': {}}
    for vname, vdesc in variants.items():
        cols = slice(0, 24) if vname.startswith('eeg24') else slice(None)
        res['variants'][vname] = {'desc': vdesc, 'models': {}}
        for mname, m in models.items():
            m.fit(X[tr][:, cols], y[tr])
            pv = m.predict(X[va][:, cols])
            res['variants'][vname]['models'][mname] = metrics(y[va], pv)
    (out / 'val_smoke.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (out / 'split_csbrain.json').write_text(json.dumps(split_doc, indent=1, ensure_ascii=False))
    print(json.dumps({'epochs': counts, 'overlap': overlap,
                      'val_ba': {vn: {mn: round(mv['ba'], 4) for mn, mv in v['models'].items()}
                                 for vn, v in res['variants'].items()},
                      'total': int(len(y))}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
