#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_scatter_eval.py — TUEV dev 上的**固定小波散射特征**评估（非 DL，无学习参数）。

上游：`exp194-tuev-scatter-feat`（83,932 窗 × 368 维，只含官方 train/val），
基线：morph224⊕morph2 等权 OOF **.6011 / val .6104**（exp163/exp170，本轮先复现）。

固定配置（预列，各报一次；不做网格）：
  1. `scatter_only`：368 维散射块 + logreg(C=.5, balanced)；
  2. `morph2_only`：166 维（复现 .5707）；
  3. `morph1_1`：morph224⊕morph2 等权概率平均（复现 .6011 基线）；
  4. `scatter_plus_morph1_1`：散射概率与 `morph1_1` 概率再 0.5/0.5 平均（**新**）；
  5. `concat_scatter_morph2`：368+166=534 维直接拼接 + logreg（**新**）；
  6. `equal3_scatter`：散射/morph224/morph2 三块等权概率平均（**新**）。

划分：train 5 折 GroupKFold（按患者前缀）；val（73 文件）只报不选；官方 eval 28,305 窗**不索引**。
指标：BA 主 + Kappa/wF1 + 逐类 recall（spsw/gped/pled 单列）。
判定：OOF > .6011 且 val 同向 ≥ .6104 才算实质提升；否则记负结果并关 TUEV dev gate 的散射方向。

用法：`.venv/bin/python tools/tuev_scatter_eval.py --out runs/<rid>/scatter_eval.json`
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, recall_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = 'runs/exp143-tuev-biot-rewindow-20261114/features_biot5s.npz'
MORPH = 'runs/exp161-tuev-morph5s-20261114/morph5s.npz'
MORPH2 = 'runs/exp163-tuev-morph2-20261114/morph2.npz'
SCATTER = 'runs/exp194-tuev-scatter-feat-20261114/scatter.npz'
CLASSES = ['spsw', 'gped', 'pled', 'eyem', 'artf', 'bckg']
LABELS = list(range(1, 7))


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=0.5, class_weight='balanced'))


def align(npz_path: str, key: str, base) -> tuple[np.ndarray, np.ndarray]:
    m = np.load(npz_path)
    names = [str(x) for x in m['file_names']]
    nwin = dict(zip(names, m['nwin']))
    off, m_off = 0, {}
    for name in names:
        m_off[name] = off
        off += int(nwin[name])
    b_names = [str(x) for x in base['file_names']]
    fidx = base['file_idx'].astype(int)
    X = np.zeros((len(fidx), m[key].shape[1]), dtype=np.float32)
    have = np.zeros(len(fidx), dtype=bool)
    for i, name in enumerate(b_names):
        rows = np.where(fidx == i)[0]
        if name not in m_off:            # 散射缓存只含 train/val；official eval 文件跳过
            continue
        assert int(nwin[name]) == len(rows), (name, nwin[name], len(rows))
        s = m_off[name]
        X[rows] = m[key][s:s + len(rows)]
        have[rows] = True
    return X, have


def metrics(y, p):
    return {'n': int(len(y)), 'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'recall': {c: float(recall_score(y, p, labels=[k], average='macro', zero_division=0))
                       for c, k in zip(CLASSES, LABELS)},
            'confusion': confusion_matrix(y, p, labels=LABELS).tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    b = np.load(BASE)
    y = b['y'].astype(int)
    fidx = b['file_idx'].astype(int)
    fsplits = np.array([str(s) for s in b['file_splits']])
    pref = np.array([str(p) for p in b['file_prefixes']])
    ws = fsplits[fidx]
    tr, va = ws == 'train', ws == 'val'
    assert not (ws[tr | va] == 'test').any()
    n_test = int((ws == 'test').sum())
    Xm, have_m = align(MORPH, 'X_morph', b)
    Xm2, have_m2 = align(MORPH2, 'X_morph2', b)
    Xs, have_s = align(SCATTER, 'X_scatter', b)
    assert have_m[tr | va].all() and have_m2[tr | va].all() and have_s[tr | va].all()
    assert not (have_s[ws == 'test']).any(), '散射缓存不应含 official eval'
    print(f'train {tr.sum()} val {va.sum()}; official eval {n_test} windows NOT indexed', flush=True)
    groups = pref[fidx][tr]
    gk = GroupKFold(5)
    splits = list(gk.split(np.zeros(int(tr.sum())), y[tr], groups))
    blocks = {'scatter': Xs, 'morph224': Xm, 'morph2': Xm2}
    oof = {}
    valp = {}
    for name, Xf in blocks.items():
        cls = np.unique(y[tr])
        prob = np.zeros((int(tr.sum()), len(cls)))
        for ti, vi in splits:
            m = clf().fit(Xf[tr][ti], y[tr][ti])
            prob[vi] = m.predict_proba(Xf[tr][vi])
        oof[name] = prob
        mv = clf().fit(Xf[tr], y[tr])
        valp[name] = mv.predict_proba(Xf[va])
        p = cls[prob.argmax(1)]
        r = metrics(y[tr], p)
        print(f'{name}: OOF BA {r["ba"]:.4f} | val {balanced_accuracy_score(y[va], cls[valp[name].argmax(1)]):.4f}', flush=True)
    # concat scatter+morph2（另起 5 折）
    Xc = np.concatenate([Xs[tr], Xm2[tr]], 1)
    prob = np.zeros((int(tr.sum()), len(np.unique(y[tr]))))
    for ti, vi in splits:
        m = clf().fit(Xc[ti], y[tr][ti])
        prob[vi] = m.predict_proba(Xc[vi])
    oof['concat_scatter_morph2'] = prob
    Xcv = np.concatenate([Xs[tr], Xm2[tr]], 1)
    Xcva = np.concatenate([Xs[va], Xm2[va]], 1)
    valp['concat_scatter_morph2'] = clf().fit(Xcv, y[tr]).predict_proba(Xcva)
    print('concat_scatter_morph2 done', flush=True)

    res = {'scope': 'TUEV 5 s protocol; train 5-fold by prefix; val reported; official eval NOT indexed',
           'n_train': int(tr.sum()), 'n_val': int(va.sum()), 'n_test_not_indexed': n_test,
           'blocks': list(blocks) + ['concat_scatter_morph2'], 'configs': {}}
    cls = np.unique(y[tr])
    combos = {
        'scatter_only': {'scatter': 1.0},
        'morph2_only': {'morph2': 1.0},
        'morph224_only': {'morph224': 1.0},
        'morph1_1': {'morph224': .5, 'morph2': .5},
        'scatter_plus_morph1_1': {'scatter': .5, 'morph224': .25, 'morph2': .25},
        'equal3_scatter': {'scatter': 1 / 3, 'morph224': 1 / 3, 'morph2': 1 / 3},
        'concat_scatter_morph2': {'concat_scatter_morph2': 1.0},
    }
    for name, w in combos.items():
        prob = sum(wt * oof[bk] for bk, wt in w.items())
        pv = sum(wt * valp[bk] for bk, wt in w.items())
        r = metrics(y[tr], cls[prob.argmax(1)])
        rv = metrics(y[va], cls[pv.argmax(1)])
        res['configs'][name] = {'oof': r, 'val': rv, 'weights': w}
        print(f'{name}: OOF {r["ba"]:.4f} val {rv["ba"]:.4f} | spsw {r["recall"]["spsw"]:.3f} '
              f'pled {r["recall"]["pled"]:.3f}', flush=True)
    res['elapsed_s'] = round(time.time() - t0, 1)
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', p, '| elapsed', res['elapsed_s'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
