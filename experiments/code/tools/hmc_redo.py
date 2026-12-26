#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_redo.py — HMC 同协议 **修正重算**（正确 CSBrain 划分：sorted 实际被试 ID）。

背景（2026-11-14 R24 发现）：本地 HMC 的被试 ID 不是连续的——有 SN152/153/154，缺 SN014/064/135。
R4 的 `hmc_csbrain_split.py` 用 `sorted(subjects)[:100]` 是对的（91,248/22,124/23,871），
但 R12/R13/R23 的训练脚本把 TRAIN 硬编码成 `SN001–SN100`，实际排除了 SN101/102（属于 train）、
并把 SN101/102 混进 val → **那三轮的数字是在错误划分下算的**。
本脚本用正确规则（sorted[:100] / [100:125] / [125:]）重算 R12/R13/R23 的关键配置：
  - `base + HGB`（R12 基线）
  - `base + HGB/logreg 集成`（R13 最优）
  - `ctx2 + HGB`、`ctx2 + HGB/logreg 集成`（R23）
  - `vote3`（R23）
train 内 5 折按患者；val 只报；**test 不索引**。

用法：uv run --extra science python tools/hmc_redo.py --cache <npz> --out runs/<rid>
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


def metrics(y, p):
    return {'n': int(len(y)), 'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'recall_per_class': {c: float(recall_score(y, p, labels=[k], average='macro',
                                                       zero_division=0))
                                 for k, c in enumerate(CLASSES)},
            'confusion': confusion_matrix(y, p, labels=list(range(5))).tolist()}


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
    X = d['X'].astype(np.float32); y = d['y'].astype(int)
    subj = d['subj'].astype(int); epoch = d['epoch'].astype(int)
    subjects = [str(s) for s in d['subjects']]
    order = sorted(subjects)
    assert len(order) == 151, len(order)
    tr_ids, va_ids, te_ids = set(order[:100]), set(order[100:125]), set(order[125:])
    split = np.array([('train' if subjects[s] in tr_ids else
                       'val' if subjects[s] in va_ids else 'test') for s in subj])
    tr, va = split == 'train', split == 'val'
    assert not (split[tr | va] == 'test').any()
    counts = {s: int((split == s).sum()) for s in ('train', 'val', 'test')}
    print('split epochs', counts, '| train IDs tail', order[98:102], '| test IDs head', order[125:128],
          flush=True)

    key = {(s, e): i for i, (s, e) in enumerate(zip(subj, epoch))}
    nb = lambda s, e, i: key.get((s, e), i)
    p1 = np.array([nb(s, e - 1, i) for i, (s, e) in enumerate(zip(subj, epoch))])
    n1 = np.array([nb(s, e + 1, i) for i, (s, e) in enumerate(zip(subj, epoch))])
    p2 = np.array([nb(s, e - 2, i) for i, (s, e) in enumerate(zip(subj, epoch))])
    n2 = np.array([nb(s, e + 2, i) for i, (s, e) in enumerate(zip(subj, epoch))])
    b = X[:, :24]
    de, th, al, be = X[:, 0:4], X[:, 4:8], X[:, 8:12], X[:, 12:16]
    eps = 1e-20
    rat = np.concatenate([th / (al + eps), al / (be + eps), (de + th) / (al + be + eps)], axis=1)
    feats = {'base': np.concatenate([b, rat, b[p1], b[n1]], axis=1),
             'ctx2': np.concatenate([b, rat, b[p2], b[p1], b[n1], b[n2]], axis=1)}
    groups = subj[tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), y[tr], groups=groups))
    res = {'split': {'train': counts['train'], 'val': counts['val'], 'test': counts['test'],
                     'train_tail': order[98:102], 'val_head': order[100:103],
                     'test_head': order[125:128]},
           'oof': {}, 'val': {}}

    def oof(Xf, maker):
        prob = np.zeros((int(tr.sum()), 5)); classes = None
        Xt = Xf[tr]
        for ti, vi in splits:
            m = maker().fit(Xt[ti], y[tr][ti])
            prob[vi] = m.predict_proba(Xt[vi]); classes = m.classes_
        return prob, classes

    p = {}
    p['base_hgb'], cls = oof(feats['base'], hgb)
    p['base_lr'], _ = oof(feats['base'], lr)
    p['ctx2_hgb'], _ = oof(feats['ctx2'], hgb)
    p['ctx2_lr'], _ = oof(feats['ctx2'], lr)
    combos = {
        'base_hgb': p['base_hgb'],
        'base_ens': 0.5 * p['base_hgb'] + 0.5 * p['base_lr'],
        'ctx2_hgb': p['ctx2_hgb'],
        'ctx2_ens': 0.5 * p['ctx2_hgb'] + 0.5 * p['ctx2_lr'],
        'vote3': (p['base_hgb'] + p['ctx2_hgb'] + p['ctx2_lr']) / 3.0,
    }
    for k, prob in combos.items():
        res['oof'][k] = metrics(y[tr], cls[prob.argmax(1)])
        print(f'{k}: OOF BA {res["oof"][k]["ba"]:.4f}', flush=True)
    best = max(res['oof'].items(), key=lambda kv: kv[1]['ba'])
    res['selected'] = {'config': best[0], 'oof_ba': best[1]['ba']}

    # val
    pv = {}
    pv['base_hgb'] = hgb().fit(feats['base'][tr], y[tr]).predict_proba(feats['base'][va])
    pv['base_ens'] = 0.5 * (pv['base_hgb'] + lr().fit(feats['base'][tr], y[tr])
                            .predict_proba(feats['base'][va]))
    pv['ctx2_hgb'] = hgb().fit(feats['ctx2'][tr], y[tr]).predict_proba(feats['ctx2'][va])
    pv['ctx2_ens'] = 0.5 * (pv['ctx2_hgb'] + lr().fit(feats['ctx2'][tr], y[tr])
                            .predict_proba(feats['ctx2'][va]))
    pv['vote3'] = (pv['base_hgb'] + pv['ctx2_hgb'] + pv['ctx2_ens'] * 2) / 4.0
    for k, prob in pv.items():
        res['val'][k] = metrics(y[va], cls[prob.argmax(1)])
        print(f'val {k}: BA {res["val"][k]["ba"]:.4f} N1 {res["val"][k]["recall_per_class"]["N1"]:.3f}',
              flush=True)
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'hmc_redo.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected'], 'split': res['split'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
