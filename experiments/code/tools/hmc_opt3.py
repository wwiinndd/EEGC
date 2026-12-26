#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_opt3.py — HMC 同协议 **dev-only** 优化第三轮。

基线（R24 更正后）：ctx2 + HGB/logreg 集成 **OOF .7015 / val .6972**。
本轮（正确 CSBrain 划分；train 5 折按患者；val 只报；**test 从不索引**）：
  1. `ctx3`：±3 epoch 上下文（180 维）；
  2. `ctx3` + 集成；
  3. **层级分类**：先 W vs 睡眠（二分类 HGB），睡眠段再做 4 类（HGB）；
  4. 集成权重网格（HGB:logreg，只在 train OOF 上选，标选择偏差）。

用法：uv run --extra science python tools/hmc_opt3.py --cache <npz> --out runs/<rid>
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


def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                          class_weight='balanced', random_state=20261114)


def lr():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced'))


def metrics(y, p):
    return {'n': int(len(y)), 'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'recall_per_class': {c: float(recall_score(y, p, labels=[k], average='macro',
                                                       zero_division=0))
                                 for k, c in enumerate(CLASSES)},
            'confusion': confusion_matrix(y, p, labels=list(range(5))).tolist()}


def csbrain_split(subjects):
    order = sorted(subjects)
    return set(order[:100]), set(order[100:125]), set(order[125:])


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
    TR, VL, TE = csbrain_split(subjects)
    split = np.array([('train' if subjects[s] in TR else
                       'val' if subjects[s] in VL else 'test') for s in subj])
    tr, va = split == 'train', split == 'val'
    assert not (split[tr | va] == 'test').any()
    print('split', {s: int((split == s).sum()) for s in ('train', 'val', 'test')}, flush=True)

    key = {(s, e): i for i, (s, e) in enumerate(zip(subj, epoch))}
    def nb(s, e, i):
        return key.get((s, e), i)
    shifts = {}
    for k in (-3, -2, -1, 1, 2, 3):
        shifts[k] = np.array([nb(s, e + k, i) for i, (s, e) in enumerate(zip(subj, epoch))])
    b = X[:, :24]
    de, th, al, be = X[:, 0:4], X[:, 4:8], X[:, 8:12], X[:, 12:16]
    eps = 1e-20
    rat = np.concatenate([th / (al + eps), al / (be + eps), (de + th) / (al + be + eps)], axis=1)
    feats = {
        'ctx2': np.concatenate([b, rat, b[shifts[-2]], b[shifts[-1]], b[shifts[1]], b[shifts[2]]],
                               axis=1),
        'ctx3': np.concatenate([b, rat, b[shifts[-3]], b[shifts[-2]], b[shifts[-1]],
                                b[shifts[1]], b[shifts[2]], b[shifts[3]]], axis=1),
    }
    groups = subj[tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), y[tr], groups=groups))
    res = {'scope': 'train 5-fold by patient; val reported; test never indexed',
           'oof': {}, 'val': {}, 'hierarchical': {}, 'weight_grid': {}}

    def oof_prob(Xf, maker):
        prob = np.zeros((int(tr.sum()), 5)); cls = None
        Xt = Xf[tr]
        for ti, vi in splits:
            m = maker().fit(Xt[ti], y[tr][ti])
            prob[vi] = m.predict_proba(Xt[vi]); cls = m.classes_
        return prob, cls

    # ctx3（ctx2 的 .7015 已在 R24 复核，不再重跑）
    p3_h, cls = oof_prob(feats['ctx3'], hgb)
    res['oof']['ctx3_hgb'] = metrics(y[tr], cls[p3_h.argmax(1)])
    p3_l, _ = oof_prob(feats['ctx3'], lr)
    res['oof']['ctx3_ens'] = metrics(y[tr], cls[(0.5 * p3_h + 0.5 * p3_l).argmax(1)])
    for k, v in res['oof'].items():
        print(k, 'OOF BA %.4f' % v['ba'], flush=True)

    # 集成权重网格（只在 train OOF）
    best = None
    Xt3 = feats['ctx3'][tr]
    for w in (0.3, 0.4, 0.5, 0.6, 0.7):
        ba = float(balanced_accuracy_score(y[tr], cls[(w * p3_h + (1 - w) * p3_l).argmax(1)]))
        res['weight_grid'][str(w)] = ba
        if best is None or ba > best[1]:
            best = (w, ba)
    res['best_weight'] = {'hgb_weight': best[0], 'oof_ba': best[1]}

    # 层级：W vs 睡眠 → 4 类
    prob_h = np.zeros((int(tr.sum()), 5))
    for ti, vi in splits:
        stage1 = hgb().fit(Xt3[ti], (y[tr][ti] == 0).astype(int))
        p_w = stage1.predict_proba(Xt3[vi])[:, 1]
        sleep_tr = y[tr][ti] > 0
        stage2 = hgb().fit(Xt3[ti][sleep_tr], y[tr][ti][sleep_tr])
        p_sleep = stage2.predict_proba(Xt3[vi])
        pred = np.where(p_w > 0.5, 0, np.array(stage2.classes_)[p_sleep.argmax(1)])
        # 转成概率（近似）：W 概率 = p_w，其余按 p_sleep 分配
        prob_h[vi] = 0.0
        prob_h[vi, 0] = p_w
        prob_h[vi, 1:] = (1 - p_w)[:, None] * p_sleep
    res['hierarchical']['ctx3'] = metrics(y[tr], cls[prob_h.argmax(1)])
    print('hierarchical OOF BA %.4f' % res['hierarchical']['ctx3']['ba'], flush=True)

    best_cfg = max([(k, v['ba']) for k, v in res['oof'].items()] +
                   [('hierarchical_ctx3', res['hierarchical']['ctx3']['ba'])],
                   key=lambda kv: kv[1])
    res['selected'] = {'config': best_cfg[0], 'oof_ba': best_cfg[1],
                       'baseline_r24': 0.7015434025603335,
                       'improved': bool(best_cfg[1] > 0.7015434025603335 + 1e-9)}

    # val（用选中配置）
    pv = {}
    pv['ctx3_hgb'] = hgb().fit(Xt3, y[tr]).predict_proba(feats['ctx3'][va])
    pv['ctx3_ens'] = 0.5 * (pv['ctx3_hgb'] + lr().fit(Xt3, y[tr]).predict_proba(feats['ctx3'][va]))
    # 层级 val
    st1 = hgb().fit(Xt3, (y[tr] == 0).astype(int))
    pw = st1.predict_proba(feats['ctx3'][va])[:, 1]
    sleep_tr = y[tr] > 0
    st2 = hgb().fit(Xt3[sleep_tr], y[tr][sleep_tr])
    ps = st2.predict_proba(feats['ctx3'][va])
    prob_va = np.zeros((int(va.sum()), 5)); prob_va[:, 0] = pw
    prob_va[:, 1:] = (1 - pw)[:, None] * ps
    pv['hierarchical_ctx3'] = prob_va
    for k, v in pv.items():
        res['val'][k] = metrics(y[va], cls[v.argmax(1)])
        print('val', k, 'BA %.4f' % res['val'][k]['ba'], flush=True)
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'hmc_opt3.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected'],
                      'val': res['val'][best_cfg[0]]['ba'],
                      'best_weight': res['best_weight'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
