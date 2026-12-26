#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_protocol_dev.py — HMC 同协议（CSBrain 100/25/26）**dev-only** 基线 + 特征对比。

数据：`runs/exp106-hmc-featcache-20261113/hmc_features.npz`（137,243 epoch × 28 维）。
划分（R4 重建）：train SN001–SN100 / val SN101–SN125 / **test SN126–SN151 不参与任何 fit/predict**。

特征变体（全部只用 train 侧统计拟合）：
  - `eeg24`：4 EEG × 5 频带 log 功率 + 总功率（严格对齐 CSBrain 的 F4/C4/O2/C3）；
  - `eeg24_ctx`：+ 前/后各 1 个 epoch（同患者内，边界重复自身）；
  - `eeg24_ratio`：+ 每导 3 个频带比（θ/α、α/β、(δ+θ)/(α+β)）= 12 维；
  - `eeg24_ratio_ctx`：以上全部 = 84 维；
  - `all88`：再加 EMG/EOG 4 维（**B 档**，输入比 CSBrain 多）。
模型：logreg / LDA / HGB / ET（按变体选）。

用法：uv run --extra science python tools/hmc_protocol_dev.py --cache <npz> --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ['W', 'N1', 'N2', 'N3', 'R']

def csbrain_split(subjects):
    """CSBrain 规则：natsorted(subject) [:100]/[100:125]/[125:]（本地 ID 不连续：有 SN152-154，缺 SN014/064/135）。"""
    order = sorted(subjects)
    return set(order[:100]), set(order[100:125]), set(order[125:])


def metrics(y, p):
    return {
        'n': int(len(y)),
        'ba': float(balanced_accuracy_score(y, p)),
        'kappa': float(cohen_kappa_score(y, p)),
        'weighted_f1': float(f1_score(y, p, average='weighted')),
        'recall_per_class': {c: float(recall_score(y, p, labels=[k], average='macro', zero_division=0))
                             for k, c in enumerate(CLASSES)},
        'confusion': confusion_matrix(y, p, labels=list(range(5))).tolist(),
    }


def clf(kind):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced'))
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    if kind == 'hgb':
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                              class_weight='balanced', random_state=20261114)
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
    X = d['X'].astype(np.float32)
    y = d['y'].astype(int)
    subj = d['subj'].astype(int)
    epoch = d['epoch'].astype(int)
    subjects = [str(s) for s in d['subjects']]
    TR, VL, TE = csbrain_split(subjects)
    split = np.array([('train' if subjects[s] in TR else
                       'val' if subjects[s] in VL else 'test') for s in subj])
    assert not set(np.array(subjects)[subj][split == 'train']) & set(VAL)
    tr = split == 'train'
    va = split == 'val'
    assert int((split == 'test').sum()) > 0 and not (split[tr | va] == 'test').any()
    print(f'train {tr.sum()} / val {va.sum()} / test {int((split == "test").sum())} (test untouched)',
          flush=True)

    # 上下文（同患者内 epoch±1）
    key = {(s, e): i for i, (s, e) in enumerate(zip(subj, epoch))}
    prev = np.array([key.get((s, e - 1), i) for i, (s, e) in enumerate(zip(subj, epoch))])
    nxt = np.array([key.get((s, e + 1), i) for i, (s, e) in enumerate(zip(subj, epoch))])
    base24 = X[:, :24]
    emg = X[:, 24:28]
    delta, theta, alpha, beta = X[:, 0:4], X[:, 4:8], X[:, 8:12], X[:, 12:16]
    eps = 1e-20
    ratios = np.concatenate([theta / (alpha + eps), alpha / (beta + eps),
                             (delta + theta) / (alpha + beta + eps)], axis=1)
    feats = {
        'eeg24': base24,
        'eeg24_ctx': np.concatenate([base24, base24[prev], base24[nxt]], axis=1),
        'eeg24_ratio': np.concatenate([base24, ratios], axis=1),
        'eeg24_ratio_ctx': np.concatenate([base24, ratios, base24[prev], base24[nxt]], axis=1),
        'all88': np.concatenate([base24, ratios, base24[prev], base24[nxt], emg], axis=1),
    }
    plan = [('eeg24', ['logreg', 'lda', 'hgb']),
            ('eeg24_ctx', ['logreg']),
            ('eeg24_ratio', ['logreg']),
            ('eeg24_ratio_ctx', ['logreg', 'hgb']),
            ('all88', ['logreg'])]
    if args.quick:
        plan = [('eeg24', ['logreg'])]

    groups = subj[tr]
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(np.zeros(int(tr.sum())), y[tr], groups=groups))
    res = {'scope': 'train SN001-SN100, val SN101-SN125; test SN126-SN151 never indexed',
           'oof': {}, 'val': {}, 'elapsed_s': None}

    def oof_eval(name, Xf, mname):
        Xt = Xf[tr]
        oof = np.zeros(int(tr.sum()), dtype=int)
        for k, (ti, vi) in enumerate(splits):
            m = clf(mname)
            m.fit(Xt[ti], y[tr][ti])
            oof[vi] = m.predict(Xt[vi])
            print(f'  {name}+{mname} fold{k}: BA '
                  f'{balanced_accuracy_score(y[tr][vi], oof[vi]):.4f}', flush=True)
        r = metrics(y[tr], oof)
        res['oof'][f'{name}_{mname}'] = r
        print(f'{name}+{mname}: OOF BA {r["ba"]:.4f} K {r["kappa"]:.4f} '
              f'N1 {r["recall_per_class"]["N1"]:.3f}', flush=True)
        return r

    for name, models in plan:
        for mname in models:
            oof_eval(name, feats[name], mname)

    best = max(res['oof'].items(), key=lambda kv: kv[1]['ba'])
    res['selected'] = {'config': best[0], 'oof_ba': best[1]['ba']}
    name, mname = best[0].rsplit('_', 1)
    m = clf(mname).fit(feats[name][tr], y[tr])
    pv = m.predict(feats[name][va])
    res['val'][best[0]] = metrics(y[va], pv)
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'hmc_dev.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected'],
                      'val_ba': res['val'][best[0]]['ba'],
                      'val_N1': res['val'][best[0]]['recall_per_class']['N1'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
