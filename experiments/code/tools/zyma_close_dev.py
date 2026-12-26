#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_close_dev.py — Zyma（NeuroLM 协议）**dev-only** 收口轮。

候选（train 00–25 LOSO 窗级 BA；val 26–30 只报；**test 31–35 不加载**）：
  1. 基线复核：tan5(4s+2s)+bp_rel + logreg(C=3)；
  2. **多 C 概率平均**（C ∈ {0.3, 1, 3}，同特征）；
  3. **文件级聚合方式**：均值 / 中位 / 截尾均值（只影响文件级次口径）；
  4. **被试内 z（transductive，单列）**：按被试在自身全部窗上 z 化后再分类（上限参考，不进零样本）。

用法：uv run --extra science python tools/zyma_close_dev.py --cache <exp149 npz> --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.zyma_neurolm_protocol import NW  # noqa: E402

TRAIN = list(range(0, 26))
VAL = list(range(26, 31))
COLS = ['tan5_4s', 'tan5_2s', 'bp_rel']


def clf(C=1.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=C, class_weight='balanced'))


def load(cache: Path):
    d = np.load(cache)
    names = [k[2:] for k in d.files if k.startswith('X_')]
    per, start = {}, 0
    for fn in [str(x) for x in d['file_names']]:
        stem = Path(fn).stem
        key = (int(stem.split('_')[0].replace('Subject', '')), int(stem.split('_')[1]))
        per[key] = {n: d['X_' + n][start:start + NW] for n in names}
        start += NW
    return per


def stack(per, keys):
    X = np.concatenate([np.concatenate([per[k][c] for c in COLS], axis=1) for k in keys], axis=0)
    return X


def subj_z(X, keys):
    """按被试在自身全部窗上 z 化（transductive）。"""
    out = X.copy()
    for s in sorted({k[0] for k in keys}):
        idx = [i for i, k in enumerate(keys) if k[0] == s]
        rows = np.concatenate([np.arange(i * NW, (i + 1) * NW) for i in idx])
        mu = X[rows].mean(axis=0)
        sd = X[rows].std(axis=0) + 1e-9
        out[rows] = (X[rows] - mu) / sd
    return out


def metrics(y, p, prob):
    return {'ba': float(balanced_accuracy_score(y, p)), 'n': int(len(y)),
            'auc': float(roc_auc_score(y, prob)) if len(set(y.tolist())) > 1 else None}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    per = load(Path(args.cache))
    keys = [(s, c) for s in TRAIN for c in (1, 2)]
    keys_va = [(s, c) for s in VAL for c in (1, 2)]
    X = stack(per, keys)
    Xva = stack(per, keys_va)
    owner = np.repeat(np.arange(len(keys)), NW)
    subj = np.array([k[0] for k in keys])
    win_y = np.repeat([0 if c == 1 else 1 for (_, c) in keys], NW)
    file_y = np.array([0 if c == 1 else 1 for (_, c) in keys])
    va_y = np.repeat([0 if c == 1 else 1 for (_, c) in keys_va], NW)
    va_fy = np.array([0 if c == 1 else 1 for (_, c) in keys_va])
    res = {'scope': 'train 00-25 LOSO; val 26-30 reported; test 31-35 not loaded',
           'variants': {}, 'file_aggregation': {}, 'transductive_subjz': {}, 'elapsed_s': None}

    def loso_prob(Cs):
        prob = np.zeros(len(win_y))
        for s in TRAIN:
            te = subj == s
            acc = np.zeros(int(te.sum() * NW))
            for C in Cs:
                m = clf(C).fit(X[~np.isin(owner, np.where(te)[0])],
                               win_y[~np.isin(owner, np.where(te)[0])])
                acc += m.predict_proba(X[np.isin(owner, np.where(te)[0])])[:, 1]
            prob[np.isin(owner, np.where(te)[0])] = acc / len(Cs)
        return prob

    # 1) 基线
    p3 = loso_prob([3.0])
    res['variants']['C3_baseline'] = metrics(win_y, (p3 > .5).astype(int), p3)
    # 2) 多 C 平均
    pm = loso_prob([0.3, 1.0, 3.0])
    res['variants']['multiC_avg(0.3,1,3)'] = metrics(win_y, (pm > .5).astype(int), pm)
    # 3) 文件级聚合方式（用 C3 基线的概率）
    fp = np.array([p3[owner == i] for i in range(len(keys))], dtype=object)
    agg = {}
    mean_p = np.array([v.mean() for v in fp])
    med_p = np.array([np.median(v) for v in fp])
    trim_p = np.array([np.mean(np.sort(v)[int(.1 * len(v)):len(v) - int(.1 * len(v))]) for v in fp])
    for name, p_ in (('mean', mean_p), ('median', med_p), ('trim10', trim_p)):
        agg[name] = {'ba': float(balanced_accuracy_score(file_y, (p_ > .5).astype(int))),
                     'kappa': float(cohen_kappa_score(file_y, (p_ > .5).astype(int)))}
    res['file_aggregation'] = agg

    # 4) transductive：被试内 z
    Xz = subj_z(X, keys)
    prob_z = np.zeros(len(win_y))
    for s in TRAIN:
        te = subj == s
        m = clf(3.0).fit(Xz[~np.isin(owner, np.where(te)[0])],
                         win_y[~np.isin(owner, np.where(te)[0])])
        prob_z[np.isin(owner, np.where(te)[0])] = m.predict_proba(Xz[np.isin(owner, np.where(te)[0])])[:, 1]
    res['transductive_subjz'] = {**metrics(win_y, (prob_z > .5).astype(int), prob_z),
                                 'transductive': True,
                                 'note': '按被试在自身全部窗上 z 化；不可与零样本数字并列'}

    # val（用最优零样本配置 C3 报）
    m = clf(3.0).fit(X, win_y)
    pv = m.predict_proba(Xva)[:, 1]
    fpv = np.array([pv[i * NW:(i + 1) * NW].mean() for i in range(len(keys_va))])
    res['val'] = {'window_ba': float(balanced_accuracy_score(va_y, (pv > .5).astype(int))),
                  'file_ba': float(balanced_accuracy_score(va_fy, (fpv > .5).astype(int))),
                  'file_kappa': float(cohen_kappa_score(va_fy, (fpv > .5).astype(int)))}

    base = res['variants']['C3_baseline']['ba']
    best = max(res['variants'].items(), key=lambda kv: kv[1]['ba'])
    res['best'] = {'config': best[0], 'window_ba': best[1]['ba'], 'baseline': base,
                   'improved': bool(best[1]['ba'] > base + 1e-9)}
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'zyma_close.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
