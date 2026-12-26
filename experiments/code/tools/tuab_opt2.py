#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuab_opt2.py — TUAB 同协议 **dev-only** 优化第一轮。

基线（R15）：all128+HGB，recording 级 OOF **BA .8419**（val .8580）；abnormal recall .776 是短板。
本轮候选：
  1. **±1 窗上下文**（同 recording 内相邻 10 s 窗，384 维）+ HGB；
  2. **概率集成**（HGB ⊕ logreg）；
  3. **recording 级阈值扫描**（在 train OOF 上选，报告 BA 与 abnormal recall 的 trade-off）；
  4. HGB 超参（max_iter 500 / max_leaf 31）——只测一个。

train 2,192 files / val 522 files；**test 276 files 从不索引**。

用法：uv run --extra science python tools/tuab_opt2.py --cache <npz> --out runs/<rid>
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
                             confusion_matrix, f1_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def hgb(**kw):
    base = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, class_weight='balanced',
                random_state=20261114)
    base.update(kw)
    return HistGradientBoostingClassifier(**base)


def lr():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=1000, C=0.5, class_weight='balanced'))


def rec_metrics(fidx, prob, y_file, thr=0.5):
    ids = np.unique(fidx)
    score = np.array([prob[fidx == i].mean() for i in ids])
    pred = (score > thr).astype(int)
    return {'n_recordings': int(len(ids)),
            'ba': float(balanced_accuracy_score(y_file, pred)),
            'auc': float(roc_auc_score(y_file, score)),
            'kappa': float(cohen_kappa_score(y_file, pred)),
            'weighted_f1': float(f1_score(y_file, pred, average='weighted')),
            'recall': [float(recall_score(y_file, pred, labels=[k], average='macro',
                                          zero_division=0)) for k in (0, 1)],
            'confusion': confusion_matrix(y_file, pred, labels=[0, 1]).tolist()}, score


def build_context(X, fidx):
    n = len(X)
    prev = np.arange(n); nxt = np.arange(n)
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
    Xb = np.concatenate([d['X_bp80'], d['X_se16'], d['X_slope16'], d['X_tot16']], axis=1)
    y = d['y'].astype(int)
    fidx = d['file_idx'].astype(int)
    fsplit = np.array([str(s) for s in d['file_split']])
    fpat = np.array([str(p) for p in d['file_patients']])
    flab = np.array([0 if str(v) == 'normal' else 1 for v in d['file_labels']])
    ws = fsplit[fidx]
    tr = ws == 'train'; va = ws == 'val'
    assert not (ws[tr | va] == 'test').any()
    assert int((ws == 'test').sum()) == 36945
    print(f'train {tr.sum()} val {va.sum()}; test not indexed', flush=True)
    Xc = build_context(Xb, fidx)
    groups = fpat[fidx][tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), y[tr], groups=groups))
    res = {'scope': 'train 5-fold by patient; val reported; test never indexed',
           'oof': {}, 'val': {}, 'threshold': {}}

    def oof_prob(Xf, maker):
        prob = np.zeros(int(tr.sum()))
        Xt = Xf[tr]
        for ti, vi in splits:
            m = maker().fit(Xt[ti], y[tr][ti])
            prob[vi] = m.predict_proba(Xt[vi])[:, 1]
        return prob

    fids_tr = fidx[tr]
    uniq = np.unique(fids_tr)
    y_file_tr = np.array([flab[u] for u in uniq])
    p = {}
    p['all128_hgb'] = oof_prob(Xb, hgb)
    r, _ = rec_metrics(fids_tr, p['all128_hgb'], y_file_tr)
    res['oof']['all128_hgb'] = r
    print('all128_hgb OOF recBA %.4f' % r['ba'], flush=True)

    p['all128_lr'] = oof_prob(Xb, lr)
    r, _ = rec_metrics(fids_tr, p['all128_lr'], y_file_tr)
    res['oof']['all128_lr'] = r
    print('all128_lr OOF recBA %.4f' % r['ba'], flush=True)

    p['all128_ens'] = 0.5 * p['all128_hgb'] + 0.5 * p['all128_lr']
    r, _ = rec_metrics(fids_tr, p['all128_ens'], y_file_tr)
    res['oof']['all128_ens'] = r
    print('all128_ens OOF recBA %.4f' % r['ba'], flush=True)

    p['ctx384_hgb'] = oof_prob(Xc, hgb)
    r, _ = rec_metrics(fids_tr, p['ctx384_hgb'], y_file_tr)
    res['oof']['ctx384_hgb'] = r
    print('ctx384_hgb OOF recBA %.4f' % r['ba'], flush=True)

    p['all128_hgb_m500'] = oof_prob(Xb, lambda: hgb(max_iter=500))
    r, _ = rec_metrics(fids_tr, p['all128_hgb_m500'], y_file_tr)
    res['oof']['all128_hgb_m500'] = r
    print('all128_hgb_m500 OOF recBA %.4f' % r['ba'], flush=True)

    best = max(res['oof'].items(), key=lambda kv: kv[1]['ba'])
    res['selected'] = {'config': best[0], 'oof_recording_ba': best[1]['ba'],
                       'baseline_r15': 0.8419267938260656,
                       'improved': bool(best[1]['ba'] > 0.8419267938260656 + 1e-9)}

    # 阈值扫描（在 OOF 上；只报告 trade-off，最终 test 用预注册阈值 .5 或 train 内选）
    scores, _ = rec_metrics(fids_tr, p[best[0]], y_file_tr)
    ids = np.unique(fids_tr)
    sc = np.array([p[best[0]][fids_tr == i].mean() for i in ids])
    sweep = {}
    for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        m, _ = rec_metrics(fids_tr, p[best[0]], y_file_tr, thr)
        sweep[str(thr)] = {'ba': m['ba'], 'recall': m['recall']}
    res['threshold'] = {'config': best[0], 'sweep': sweep,
                        'note': '阈值扫描只在 train OOF 上做；P3 test 固定用 train 内选出的阈值'}

    # val
    pv = {}
    pv['all128_hgb'] = hgb().fit(Xb[tr], y[tr]).predict_proba(Xb[va])[:, 1]
    pv['all128_lr'] = lr().fit(Xb[tr], y[tr]).predict_proba(Xb[va])[:, 1]
    pv['all128_ens'] = 0.5 * (pv['all128_hgb'] + pv['all128_lr'])
    pv['ctx384_hgb'] = hgb().fit(Xc[tr], y[tr]).predict_proba(Xc[va])[:, 1]
    pv['all128_hgb_m500'] = hgb(max_iter=500).fit(Xb[tr], y[tr]).predict_proba(Xb[va])[:, 1]
    fids_va = fidx[va]
    uniq_va = np.unique(fids_va)
    y_file_va = np.array([flab[u] for u in uniq_va])
    for k, prob in pv.items():
        r, _ = rec_metrics(fids_va, prob, y_file_va)
        res['val'][k] = r
        print(f'val {k}: recBA {r["ba"]:.4f}', flush=True)
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'tuab_opt2.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected'],
                      'val_best': res['val'][best[0]]['ba'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
