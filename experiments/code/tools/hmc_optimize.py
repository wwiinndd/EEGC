#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_optimize.py — HMC 同协议（CSBrain 100/25/26）**dev-only** 优化第一轮。

基线（R12）：eeg24_ratio_ctx + HGB，train OOF BA **.6777**。
候选（全部只在 train 内 5 折按患者评估；val 只报；**test SN126–151 从不索引**）：
  1. `diff`：+ 一阶/二阶时间差分（epoch−(prev)、prev−2·cur+next）；
  2. `ctx2`：上下文扩到 ±2 epoch（96 维）；
  3. `rel`：+ 每导相对频带功率（band/total）；
  4. `n1stage`：HGB + N1 专用二分类覆盖（阈值 .5）；
  5. `ens`：HGB 与 logreg 概率平均。

用法：uv run --extra science python tools/hmc_optimize.py --cache <npz> --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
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
N1 = 1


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


def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                          class_weight='balanced', random_state=20261114)


def lr():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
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
    tr = split == 'train'
    va = split == 'val'
    assert not (split[tr | va] == 'test').any()
    print(f'train {tr.sum()} / val {va.sum()} / test {int((split == "test").sum())} untouched',
          flush=True)

    key = {(s, e): i for i, (s, e) in enumerate(zip(subj, epoch))}
    def nb(s, e, i):
        return key.get((s, e), i)
    prev1 = np.array([nb(s, e - 1, i) for i, (s, e) in enumerate(zip(subj, epoch))])
    next1 = np.array([nb(s, e + 1, i) for i, (s, e) in enumerate(zip(subj, epoch))])
    prev2 = np.array([nb(s, e - 2, i) for i, (s, e) in enumerate(zip(subj, epoch))])
    next2 = np.array([nb(s, e + 2, i) for i, (s, e) in enumerate(zip(subj, epoch))])

    base24 = X[:, :24]
    delta, theta, alpha, beta = X[:, 0:4], X[:, 4:8], X[:, 8:12], X[:, 12:16]
    eps = 1e-20
    ratios = np.concatenate([theta / (alpha + eps), alpha / (beta + eps),
                             (delta + theta) / (alpha + beta + eps)], axis=1)
    total = X[:, 20:24]
    rel = X[:, :20] / np.maximum(np.tile(total, (1, 5)), eps)   # 列序 = band*4+ch
    diff1 = base24 - base24[prev1]
    diff2 = base24[prev1] - 2 * base24 + base24[next1]

    feats = {
        'base': np.concatenate([base24, ratios, base24[prev1], base24[next1]], axis=1),
        'diff': np.concatenate([base24, ratios, base24[prev1], base24[next1], diff1, diff2], axis=1),
        'ctx2': np.concatenate([base24, ratios, base24[prev2], base24[prev1],
                                base24[next1], base24[next2]], axis=1),
        'rel': np.concatenate([base24, ratios, rel, base24[prev1], base24[next1]], axis=1),
    }
    groups = subj[tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), y[tr], groups=groups))
    res = {'scope': 'train SN001-SN100 5-fold by patient; val reported; test never indexed',
           'oof': {}, 'val': {}, 'elapsed_s': None}

    def run(name, Xf, ensemble=False, n1stage=False):
        Xt = Xf[tr]
        oof = np.zeros(int(tr.sum()), dtype=int)
        for k, (ti, vi) in enumerate(splits):
            m = hgb().fit(Xt[ti], y[tr][ti])
            if ensemble:
                m2 = lr().fit(Xt[ti], y[tr][ti])
                prob = 0.5 * m.predict_proba(Xt[vi]) + 0.5 * m2.predict_proba(Xt[vi])
                pred = prob.argmax(axis=1)
            else:
                pred = m.predict(Xt[vi])
            if n1stage:
                mb = hgb().fit(Xt[ti], (y[tr][ti] == N1).astype(int))
                pn1 = mb.predict_proba(Xt[vi])[:, 1]
                pred = np.where(pn1 > 0.5, N1, pred)
            oof[vi] = pred
            print(f'  {name} fold{k}: BA {balanced_accuracy_score(y[tr][vi], oof[vi]):.4f}', flush=True)
        r = metrics(y[tr], oof)
        res['oof'][name] = r
        print(f'{name}: OOF BA {r["ba"]:.4f} K {r["kappa"]:.4f} N1 {r["recall_per_class"]["N1"]:.3f}',
              flush=True)
        return r

    for name, Xf in feats.items():
        run(name, Xf)
    run('base+ens', feats['base'], ensemble=True)
    run('base+n1stage', feats['base'], n1stage=True)

    best = max(res['oof'].items(), key=lambda kv: kv[1]['ba'])
    res['selected'] = {'config': best[0], 'oof_ba': best[1]['ba']}
    name = best[0]
    Xf = feats.get(name, feats['base'])
    m = hgb().fit(Xf[tr], y[tr])
    pv = m.predict(Xf[va])
    res['val'][name] = metrics(y[va], pv)
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'hmc_optimize.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected'], 'val_ba': res['val'][name]['ba'],
                      'val_N1': res['val'][name]['recall_per_class']['N1'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
