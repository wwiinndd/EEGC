#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuab_opt3.py — TUAB 同协议 **dev-only** 优化第二轮（收口）：形态特征。

基线（R15）**.8419**；R25（上下文/集成/阈值/超参）无实质提升。
本轮用 TUEV 的成功经验：**形态特征**（line length/Hjorth/峰度/前后半比 + 跨导同步 = 130 维）。
候选：morph130、base+morph、投票（base-HGB ⊕ morph-HGB）、两阶段 abnormal 专家。
train 2,192 files 5 折按患者；val 522 只报；**test 276 files 从不索引**。

用法：uv run --extra science python tools/tuab_opt3.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold

BASE = 'runs/exp154-tuab-rewindow-20261114/features_tuab.npz'
MORPH = 'runs/exp168-tuab-morph-20261114/morph_tuab.npz'


def hgb(**kw):
    b = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, class_weight='balanced',
             random_state=20261114)
    b.update(kw)
    return HistGradientBoostingClassifier(**b)


def rec_metrics(fidx, prob, y_file, thr=0.5):
    ids = np.unique(fidx)
    score = np.array([prob[fidx == i].mean() for i in ids])
    pred = (score > thr).astype(int)
    return {'n_recordings': int(len(ids)), 'ba': float(balanced_accuracy_score(y_file, pred)),
            'auc': float(roc_auc_score(y_file, score)), 'kappa': float(cohen_kappa_score(y_file, pred)),
            'weighted_f1': float(f1_score(y_file, pred, average='weighted')),
            'recall': [float(recall_score(y_file, pred, labels=[k], average='macro', zero_division=0))
                       for k in (0, 1)],
            'confusion': confusion_matrix(y_file, pred, labels=[0, 1]).tolist()}


def load():
    b = np.load(BASE); m = np.load(MORPH)
    b_names = [str(x) for x in b['file_names']]
    m_names = [str(x) for x in m['file_names']]
    m_nwin = dict(zip(m_names, m['nwin']))
    m_off, off = {}, 0
    for name, n in zip(m_names, m['nwin']):
        m_off[name] = off; off += int(n)
    Xb = np.concatenate([b['X_bp80'], b['X_se16'], b['X_slope16'], b['X_tot16']], axis=1)
    y = b['y'].astype(int); fidx = b['file_idx'].astype(int)
    fsplit = np.array([str(s) for s in b['file_split']])
    fpat = np.array([str(p) for p in b['file_patients']])
    flab = np.array([0 if str(v) == 'normal' else 1 for v in b['file_labels']])
    Xm = np.zeros((len(y), m['X_morph'].shape[1]), dtype=np.float32)
    for i, name in enumerate(b_names):
        rows = np.where(fidx == i)[0]
        assert int(m_nwin[name]) == len(rows), (name, m_nwin[name], len(rows))
        s = m_off[name]
        Xm[rows] = m['X_morph'][s:s + len(rows)]
    return Xb, Xm, y, fidx, fsplit, fpat, flab


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Xb, Xm, y, fidx, fsplit, fpat, flab = load()
    ws = fsplit[fidx]
    tr = ws == 'train'; va = ws == 'val'
    assert not (ws[tr | va] == 'test').any() and int((ws == 'test').sum()) == 36945
    print(f'train {tr.sum()} val {va.sum()}; test not indexed; morph {Xm.shape}', flush=True)
    sets = {'base128': Xb, 'morph130': Xm, 'base+morph': np.concatenate([Xb, Xm], axis=1)}
    groups = fpat[fidx][tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), y[tr], groups=groups))
    res = {'scope': 'train 5-fold by patient; val reported; test never indexed', 'oof': {}, 'val': {}}

    def oof_prob(Xf, maker, returns_prob=True):
        prob = np.zeros(int(tr.sum()))
        Xt = Xf[tr]
        for ti, vi in splits:
            m = maker().fit(Xt[ti], y[tr][ti])
            prob[vi] = m.predict_proba(Xt[vi])[:, 1]
        return prob

    fids = fidx[tr]
    uniq = np.unique(fids)
    y_file = np.array([flab[u] for u in uniq])
    p = {}
    for name, maker in [('base128_hgb', hgb), ('morph130_hgb', hgb),
                        ('base+morph_hgb', hgb)]:
        Xf = sets[name.replace('_hgb', '')]
        p[name] = oof_prob(Xf, maker)
        res['oof'][name] = rec_metrics(fids, p[name], y_file)
        print(name, 'OOF recBA %.4f' % res['oof'][name]['ba'], flush=True)
    p['vote(base,morph)'] = 0.5 * p['base128_hgb'] + 0.5 * p['morph130_hgb']
    res['oof']['vote(base,morph)'] = rec_metrics(fids, p['vote(base,morph)'], y_file)
    print('vote', 'OOF recBA %.4f' % res['oof']['vote(base,morph)']['ba'], flush=True)

    # 两阶段 abnormal 专家（用 base+morph）
    Xq = sets['base+morph'][tr]
    prob2 = np.zeros(int(tr.sum()))
    for ti, vi in splits:
        yb = (y[tr][ti] == 1).astype(int)
        m = hgb().fit(Xq[ti], yb)
        prob2[vi] = m.predict_proba(Xq[vi])[:, 1]
    res['oof']['twostage_abn_base+morph'] = {**rec_metrics(fids, prob2, y_file),
                                             'note': '两阶段用 abnormal 概率当 recording 分数'}
    print('twostage', 'OOF recBA %.4f' % res['oof']['twostage_abn_base+morph']['ba'], flush=True)

    best = max(res['oof'].items(), key=lambda kv: kv[1]['ba'])
    res['selected'] = {'config': best[0], 'oof_recording_ba': best[1]['ba'],
                       'baseline_r15': 0.8419267938260656,
                       'improved': bool(best[1]['ba'] > 0.8419267938260656 + 0.002)}
    # val：按选中配置
    fids_va = fidx[va]
    uniq_va = np.unique(fids_va)
    y_file_va = np.array([flab[u] for u in uniq_va])
    pv = {}
    pv['base128_hgb'] = hgb().fit(Xb[tr], y[tr]).predict_proba(Xb[va])[:, 1]
    pv['morph130_hgb'] = hgb().fit(Xm[tr], y[tr]).predict_proba(Xm[va])[:, 1]
    pv['base+morph_hgb'] = hgb().fit(sets['base+morph'][tr], y[tr]).predict_proba(
        sets['base+morph'][va])[:, 1]
    pv['vote(base,morph)'] = 0.5 * (pv['base128_hgb'] + pv['morph130_hgb'])
    yb = (y[tr] == 1).astype(int)
    pv['twostage_abn_base+morph'] = hgb().fit(sets['base+morph'][tr], yb).predict_proba(
        sets['base+morph'][va])[:, 1]
    for k, v in pv.items():
        res['val'][k] = rec_metrics(fids_va, v, y_file_va)
        print('val', k, 'recBA %.4f' % res['val'][k]['ba'], flush=True)
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'tuab_opt3.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected'],
                      'val_best': res['val'][best[0]]['ba'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
