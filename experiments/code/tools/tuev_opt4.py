#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_opt4.py — TUEV 同协议 **dev-only** 优化第四轮：三块特征的概率加权（权重在 train OOF 上选）。

基线：R22 的 morph224⊕morph2（1:1）**OOF BA .6011**。
本轮：把三个特征块各自训练 logreg，得到 OOF 概率后做**权重网格**（步长 0.1，和=1）：
  块 = {morph224, morph2, base128}；比较 1:1、等权、以及网格最优。
预注册口径：权重只在 train OOF 上选；val 只报；**test 28,305 窗不索引**。

用法：uv run --extra science python tools/tuev_opt4.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = 'runs/exp143-tuev-biot-rewindow-20261114/features_biot5s.npz'
MORPH = 'runs/exp161-tuev-morph5s-20261114/morph5s.npz'
MORPH2 = 'runs/exp163-tuev-morph2-20261114/morph2.npz'
CLASSES = ['spsw', 'gped', 'pled', 'eyem', 'artf', 'bckg']
LABELS = list(range(1, 7))


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=0.5, class_weight='balanced'))


def metrics(y, p):
    return {'n': int(len(y)), 'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'spsw_recall': float(recall_score(y, p, labels=[1], average='macro', zero_division=0)),
            'recall_per_class': {c: float(recall_score(y, p, labels=[k], average='macro',
                                                       zero_division=0))
                                 for c, k in zip(CLASSES, LABELS)},
            'confusion': confusion_matrix(y, p, labels=LABELS).tolist()}


def align(base_npz, npz, key):
    b = np.load(base_npz); m = np.load(npz)
    b_names = [str(x) for x in b['file_names']]
    m_names = [str(x) for x in m['file_names']]
    m_nwin = dict(zip(m_names, m['nwin']))
    off, m_off = 0, {}
    for name, n in zip(m_names, m['nwin']):
        m_off[name] = off; off += int(n)
    y = b['y'].astype(int); fidx = b['file_idx'].astype(int)
    fsplits = np.array([str(s) for s in b['file_splits']])
    pref = np.array([str(p) for p in b['file_prefixes']])
    X = np.zeros((len(y), m[key].shape[1]), dtype=np.float32)
    for i, name in enumerate(b_names):
        rows = np.where(fidx == i)[0]
        assert int(m_nwin[name]) == len(rows)
        s = m_off[name]
        X[rows] = m[key][s:s + len(rows)]
    return X, y, fidx, fsplits, pref


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = np.load(BASE)
    y = d['y'].astype(int)
    fidx = d['file_idx'].astype(int)
    fsplits = np.array([str(s) for s in d['file_splits']])
    pref = np.array([str(p) for p in d['file_prefixes']])
    Xbase = np.concatenate([d['X_bp80'], d['X_se16'], d['X_slope16'], d['X_tot16']], axis=1)
    Xm, _, _, _, _ = align(BASE, MORPH, 'X_morph')
    Xm2, _, _, _, _ = align(BASE, MORPH2, 'X_morph2')
    ws = fsplits[fidx]
    tr, va = ws == 'train', ws == 'val'
    assert not (ws[tr | va] == 'test').any() and int((ws == 'test').sum()) == 28305
    print(f'train {tr.sum()} val {va.sum()}; test not indexed', flush=True)
    blocks = {'base128': Xbase, 'morph224': Xm, 'morph2_166': Xm2}
    groups = pref[fidx][tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), y[tr], groups=groups))

    oof, val_prob, classes = {}, {}, None
    for name, Xf in blocks.items():
        prob = np.zeros((int(tr.sum()), 6))
        Xt = Xf[tr]
        for ti, vi in splits:
            m = clf().fit(Xt[ti], y[tr][ti])
            prob[vi] = m.predict_proba(Xt[vi]); classes = m.classes_
        oof[name] = prob
        val_prob[name] = clf().fit(Xt, y[tr]).predict_proba(Xf[va])
        r = metrics(y[tr], classes[prob.argmax(1)])
        print(f'{name}: OOF BA {r["ba"]:.4f}', flush=True)

    res = {'scope': 'train 5-fold by prefix; weights selected on train OOF; val reported; test never indexed',
           'blocks': list(blocks), 'baselines': {}, 'weight_grid': {}, 'val': {}}
    combos = {'morph_only': {'morph224': 1.0},
              'morph1:morph2_1:1': {'morph224': .5, 'morph2_166': .5},
              'equal3': {'base128': 1 / 3, 'morph224': 1 / 3, 'morph2_166': 1 / 3},
              'base_small': {'base128': .1, 'morph224': .45, 'morph2_166': .45}}
    for k, w in combos.items():
        prob = sum(wt * oof[b] for b, wt in w.items())
        res['baselines'][k] = metrics(y[tr], classes[prob.argmax(1)])
        pv = sum(wt * val_prob[b] for b, wt in w.items())
        res['val'][k] = metrics(y[va], classes[pv.argmax(1)])
        print(k, 'OOF %.4f val %.4f' % (res['baselines'][k]['ba'], res['val'][k]['ba']), flush=True)

    # 权重网格（步长 .1，和=1）
    best = None
    for wb in np.arange(0, 1.01, 0.1):
        for wm in np.arange(0, 1.01 - wb + 1e-9, 0.1):
            w2 = 1.0 - wb - wm
            w = {'base128': float(round(wb, 1)), 'morph224': float(round(wm, 1)),
                 'morph2_166': float(round(w2, 1))}
            prob = sum(wt * oof[b] for b, wt in w.items())
            ba = float(balanced_accuracy_score(y[tr], classes[prob.argmax(1)]))
            res['weight_grid'][f'{w["base128"]:.1f}/{w["morph224"]:.1f}/{w["morph2_166"]:.1f}'] = ba
            if best is None or ba > best[1]:
                best = (w, ba)
    res['best_weights'] = {'weights': best[0], 'oof_ba': best[1]}
    pv = sum(wt * val_prob[b] for b, wt in best[0].items())
    res['val']['best_weights'] = metrics(y[va], classes[pv.argmax(1)])
    res['improved'] = bool(best[1] > 0.6011136397322799 + 1e-9)
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'tuev_opt4.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'best_weights': res['best_weights'],
                      'val_best': res['val']['best_weights']['ba'],
                      'improved_vs_r22': res['improved'], 'elapsed': res['elapsed_s']},
                     indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
