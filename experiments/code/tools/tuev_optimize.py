#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_optimize.py — TUEV 同协议 dev 优化（上下文窗 + spsw 处理 + 类权重）。

数据：exp143 缓存（112,237 窗 × 128 维，文件内窗按时间连续）。
**test 窗（28,305）从不索引**。

候选（全部只用 train 内 5 折，按文件前缀分组；val 只报）：
  1. `base128`：单窗 128 维（R10 基线）；
  2. `ctx384`：单窗 + 前一窗 + 后一窗（同文件内，边界处用自身重复）；
  3. `ctx384_wK`：同上 + spsw 类权重 ×K（K=3/5/10）；
  4. `ctx384_2stage`：6 类 logreg + **spsw 专用二分类**（OvR logreg），
     若 spsw 二分类概率 > 0.5（固定阈值）则覆盖预测为 spsw；
  5. `base128_wK`：单窗 + 类权重（对照，看提升来自上下文还是权重）。

用法：uv run --extra science python tools/tuev_optimize.py --cache <npz> --out runs/<rid>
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

CLASSES = ['spsw', 'gped', 'pled', 'eyem', 'artf', 'bckg']
LABELS = list(range(1, 7))
SPW = 1


def metrics(y, p):
    return {
        'n': int(len(y)),
        'ba': float(balanced_accuracy_score(y, p)),
        'kappa': float(cohen_kappa_score(y, p)),
        'weighted_f1': float(f1_score(y, p, average='weighted')),
        'macro_f1': float(f1_score(y, p, average='macro')),
        'spsw_recall': float(recall_score(y, p, labels=[SPW], average='macro', zero_division=0)),
        'recall_per_class': {c: float(recall_score(y, p, labels=[k], average='macro', zero_division=0))
                             for c, k in zip(CLASSES, LABELS)},
        'confusion': confusion_matrix(y, p, labels=LABELS).tolist(),
    }


def logreg(C=0.5, w=None):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=C, class_weight=w,
                                            random_state=20261114))


def build_context(X, fidx, tr_mask):
    """(n,128) + 同文件前/后窗 → (n,384)。文件内首/尾窗用自身重复。"""
    n = len(X)
    prev = np.arange(n)
    nxt = np.arange(n)
    same_prev = np.r_[False, fidx[1:] == fidx[:-1]]
    same_next = np.r_[fidx[:-1] == fidx[1:], False]
    prev[1:] = np.where(same_prev[1:], np.arange(n - 1), np.arange(n)[1:])
    nxt[:-1] = np.where(same_next[:-1], np.arange(1, n), np.arange(n)[:-1])
    return np.concatenate([X, X[prev], X[nxt]], axis=1).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = np.load(args.cache)
    y = d['y'].astype(int)
    fidx = d['file_idx'].astype(int)
    fsplits = np.array([str(s) for s in d['file_splits']])
    pref = np.array([str(p) for p in d['file_prefixes']])
    X128 = np.concatenate([d['X_bp80'], d['X_se16'], d['X_slope16'], d['X_tot16']], axis=1)
    win_split = fsplits[fidx]
    tr = win_split == 'train'
    va = win_split == 'val'
    assert not (win_split[tr | va] == 'test').any()
    assert int((win_split == 'test').sum()) == 28305
    print(f'train {tr.sum()} / val {va.sum()}; test 28305 rows exist but never indexed', flush=True)

    X384 = build_context(X128, fidx, tr)
    groups = pref[fidx][tr]
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(np.zeros(int(tr.sum())), y[tr], groups=groups))

    res = {'scope': 'train 5-fold by prefix; val reported; test never indexed',
           'variants': {}, 'val': {}}

    def eval_variant(name, X, fit_kwargs, two_stage=False, spsw_thr=0.5):
        oof = np.zeros(int(tr.sum()), dtype=int)
        oof_sp = np.zeros(int(tr.sum()))
        Xt = X[tr]
        for k, (ti, vi) in enumerate(splits):
            m = logreg(**fit_kwargs)
            m.fit(Xt[ti], y[tr][ti])
            oof[vi] = m.predict(Xt[vi])
            if two_stage:
                ysp = (y[tr][ti] == SPW).astype(int)
                mb = logreg(**fit_kwargs)
                mb.fit(Xt[ti], ysp)
                psp = mb.predict_proba(Xt[vi])[:, 1]
                oof_sp[vi] = psp
                oof[vi] = np.where(psp > spsw_thr, SPW, oof[vi])
            print(f'  {name} fold{k}: BA {balanced_accuracy_score(y[tr][vi], oof[vi]):.4f}', flush=True)
        r = metrics(y[tr], oof)
        res['variants'][name] = r
        print(f'{name}: OOF BA {r["ba"]:.4f} K {r["kappa"]:.4f} wF1 {r["weighted_f1"]:.4f} '
              f'spsw {r["spsw_recall"]:.3f}', flush=True)
        return r

    def val_report(name, X, fit_kwargs, two_stage=False, spsw_thr=0.5):
        m = logreg(**fit_kwargs).fit(X[tr], y[tr])
        pv = m.predict(X[va])
        if two_stage:
            ysp = (y[tr] == SPW).astype(int)
            mb = logreg(**fit_kwargs).fit(X[tr], ysp)
            psp = mb.predict_proba(X[va])[:, 1]
            pv = np.where(psp > spsw_thr, SPW, pv)
        r = metrics(y[va], pv)
        res['val'][name] = r
        print(f'val {name}: BA {r["ba"]:.4f} K {r["kappa"]:.4f} spsw {r["spsw_recall"]:.3f}', flush=True)

    variants = {
        'base128': (X128, dict(C=0.5, w='balanced'), False),
        'base128_w5': (X128, dict(C=0.5, w={1: 5, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}), False),
        'ctx384': (X384, dict(C=0.5, w='balanced'), False),
        'ctx384_w3': (X384, dict(C=0.5, w={1: 3, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}), False),
        'ctx384_w5': (X384, dict(C=0.5, w={1: 5, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}), False),
        'ctx384_2stage': (X384, dict(C=0.5, w='balanced'), True),
    }
    for name, (Xv, kw, two) in variants.items():
        eval_variant(name, Xv, kw, two_stage=two)

    best = max(res['variants'].items(), key=lambda kv: kv[1]['ba'])
    res['selected'] = {'config': best[0], 'oof_ba': best[1]['ba']}
    name = best[0]
    Xv, kw, two = variants[name]
    val_report(name, Xv, kw, two_stage=two)
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'tuev_optimize.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected'], 'val_ba': res['val'][name]['ba'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
