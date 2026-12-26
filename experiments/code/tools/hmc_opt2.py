#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_opt2.py — HMC 同协议（CSBrain 100/25/26）**dev-only** 优化第二轮。

基线（R13）：base+HGB/logreg 集成 **OOF .6891**；ctx2 单独 .6885；ctx2+集成 val .7038（无 OOF）。
本轮（train SN001–100 内 5 折按患者；val 只报；**test SN126–151 从不索引**）：
  1. `ctx2` + HGB（复核 .6885）；
  2. `ctx2` + **HGB/logreg 集成**（补上 R13 缺的 OOF）；
  3. **投票**：base-HGB ⊕ ctx2-HGB ⊕ logreg；
  4. HGB 超参：lr=0.05 / max_iter=500 与 max_leaf=31（ctx2）。

用法：uv run --extra science python tools/hmc_opt2.py --cache <npz> --out runs/<rid>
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


def metrics(y, p):
    return {'n': int(len(y)), 'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'recall_per_class': {c: float(recall_score(y, p, labels=[k], average='macro',
                                                       zero_division=0))
                                 for k, c in enumerate(CLASSES)},
            'confusion': confusion_matrix(y, p, labels=list(range(5))).tolist()}


def hgb(**kw):
    base = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                class_weight='balanced', random_state=20261114)
    base.update(kw)
    return HistGradientBoostingClassifier(**base)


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
    TR, VL, TE = csbrain_split(subjects)
    split = np.array([('train' if subjects[s] in TR else
                       'val' if subjects[s] in VL else 'test') for s in subj])
    tr, va = split == 'train', split == 'val'
    assert not (split[tr | va] == 'test').any()
    print(f'train {tr.sum()} val {va.sum()} test untouched', flush=True)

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
    feats = {
        'base': np.concatenate([b, rat, b[p1], b[n1]], axis=1),
        'ctx2': np.concatenate([b, rat, b[p2], b[p1], b[n1], b[n2]], axis=1),
    }
    groups = subj[tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), y[tr], groups=groups))
    res = {'scope': 'train 5-fold by patient; val reported; test never indexed',
           'oof': {}, 'val': {}}

    def oof_probs(Xf, maker):
        prob = np.zeros((int(tr.sum()), 5)); classes = None
        Xt = Xf[tr]
        for k, (ti, vi) in enumerate(splits):
            m = maker().fit(Xt[ti], y[tr][ti])
            prob[vi] = m.predict_proba(Xt[vi]); classes = m.classes_
        return prob, classes

    probs = {}
    hgb_ctx2 = hgb()
    probs['ctx2_hgb'], cls = oof_probs(feats['ctx2'], lambda: hgb())
    res['oof']['ctx2_hgb'] = metrics(y[tr], cls[probs['ctx2_hgb'].argmax(1)])
    print('ctx2_hgb', round(res['oof']['ctx2_hgb']['ba'], 4), flush=True)

    probs['ctx2_lr'], _ = oof_probs(feats['ctx2'], lr)
    ens = 0.5 * probs['ctx2_hgb'] + 0.5 * probs['ctx2_lr']
    res['oof']['ctx2_ens'] = metrics(y[tr], cls[ens.argmax(1)])
    print('ctx2_ens', round(res['oof']['ctx2_ens']['ba'], 4), flush=True)

    probs['base_hgb'], _ = oof_probs(feats['base'], lambda: hgb())
    res['oof']['base_hgb'] = metrics(y[tr], cls[probs['base_hgb'].argmax(1)])
    print('base_hgb', round(res['oof']['base_hgb']['ba'], 4), flush=True)

    vote3 = (probs['base_hgb'] + probs['ctx2_hgb'] + probs['ctx2_lr']) / 3.0
    res['oof']['vote3(base_hgb,ctx2_hgb,ctx2_lr)'] = metrics(y[tr], cls[vote3.argmax(1)])
    print('vote3', round(res['oof']['vote3(base_hgb,ctx2_hgb,ctx2_lr)']['ba'], 4), flush=True)

    probs['ctx2_hgb_slow'], _ = oof_probs(feats['ctx2'],
                                          lambda: hgb(learning_rate=0.05, max_iter=500))
    res['oof']['ctx2_hgb_lr0.05'] = metrics(y[tr], cls[probs['ctx2_hgb_slow'].argmax(1)])
    print('ctx2_hgb_lr0.05', round(res['oof']['ctx2_hgb_lr0.05']['ba'], 4), flush=True)

    probs['ctx2_hgb_leaf31'], _ = oof_probs(feats['ctx2'], lambda: hgb(max_leaf_nodes=31))
    res['oof']['ctx2_hgb_leaf31'] = metrics(y[tr], cls[probs['ctx2_hgb_leaf31'].argmax(1)])
    print('ctx2_hgb_leaf31', round(res['oof']['ctx2_hgb_leaf31']['ba'], 4), flush=True)

    best = max(res['oof'].items(), key=lambda kv: kv[1]['ba'])
    res['selected'] = {'config': best[0], 'oof_ba': best[1]['ba'],
                       'baseline_r13': 0.6890771578654619,
                       'improved': bool(best[1]['ba'] > 0.6890771578654619 + 1e-9)}
    # val：按选中配置（只用同一族的重训；vote 用三模型平均）
    pv = {}
    pv['ctx2_hgb'] = hgb().fit(feats['ctx2'][tr], y[tr]).predict_proba(feats['ctx2'][va])
    pv['ctx2_lr'] = lr().fit(feats['ctx2'][tr], y[tr]).predict_proba(feats['ctx2'][va])
    pv['base_hgb'] = hgb().fit(feats['base'][tr], y[tr]).predict_proba(feats['base'][va])
    pv['vote3'] = (pv['base_hgb'] + pv['ctx2_hgb'] + pv['ctx2_lr']) / 3.0
    pv['ctx2_ens'] = 0.5 * pv['ctx2_hgb'] + 0.5 * pv['ctx2_lr']
    pv['ctx2_hgb_lr0.05'] = hgb(learning_rate=0.05, max_iter=500).fit(
        feats['ctx2'][tr], y[tr]).predict_proba(feats['ctx2'][va])
    pv['ctx2_hgb_leaf31'] = hgb(max_leaf_nodes=31).fit(
        feats['ctx2'][tr], y[tr]).predict_proba(feats['ctx2'][va])
    keymap = {'ctx2_hgb': 'ctx2_hgb', 'ctx2_ens': 'ctx2_ens', 'base_hgb': 'base_hgb',
              'vote3(base_hgb,ctx2_hgb,ctx2_lr)': 'vote3',
              'ctx2_hgb_lr0.05': 'ctx2_hgb_lr0.05', 'ctx2_hgb_leaf31': 'ctx2_hgb_leaf31'}
    pvv = pv[keymap[best[0]]]
    res['val'][best[0]] = metrics(y[va], cls[pvv.argmax(1)])
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'hmc_opt2.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected'],
                      'val_ba': res['val'][best[0]]['ba'],
                      'val_N1': res['val'][best[0]]['recall_per_class']['N1'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
