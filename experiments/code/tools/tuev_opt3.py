#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_opt3.py — TUEV 同协议 **dev 优化第三轮**：分频带形态 + 事件通道 + 分块投票。

基线：R21 的 morph224+logreg **OOF BA .5416**。
本轮新增（exp163 缓存，166 维）：分频带中心 line length/能量（5 带 × 16 导 × 2）、跨导同步性（2）、
事件通道特征（4）。候选：
  - morph224+morph2（390 维）
  - morph2 单独
  - base128+morph224+morph2
  - **分块投票**：morph224 模型与 morph2 模型概率平均
train 286 文件内 5 折（前缀分组）；val 只报；**test 28,305 窗不索引**。

用法：uv run --extra science python tools/tuev_opt3.py --out runs/<rid>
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

CLASSES = ['spsw', 'gped', 'pled', 'eyem', 'artf', 'bckg']
LABELS = list(range(1, 7))


def metrics(y, p):
    return {'n': int(len(y)), 'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'macro_f1': float(f1_score(y, p, average='macro')),
            'spsw_recall': float(recall_score(y, p, labels=[1], average='macro', zero_division=0)),
            'recall_per_class': {c: float(recall_score(y, p, labels=[k], average='macro',
                                                       zero_division=0))
                                 for c, k in zip(CLASSES, LABELS)},
            'confusion': confusion_matrix(y, p, labels=LABELS).tolist()}


def clf(kind):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, C=0.5, class_weight='balanced'))
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                          class_weight='balanced', random_state=20261114)


def align_two(base_npz, morph_npz, key='X_morph'):
    b = np.load(base_npz); m = np.load(morph_npz)
    b_names = [str(x) for x in b['file_names']]
    m_names = [str(x) for x in m['file_names']]
    m_nwin = dict(zip(m_names, m['nwin']))
    Xb = np.concatenate([b['X_bp80'], b['X_se16'], b['X_slope16'], b['X_tot16']], axis=1)
    Xm = m[key]
    off, m_off = 0, {}
    for name, n in zip(m_names, m['nwin']):
        m_off[name] = off; off += int(n)
    y = b['y'].astype(int)
    fidx = b['file_idx'].astype(int)
    fsplits = np.array([str(s) for s in b['file_splits']])
    pref = np.array([str(p) for p in b['file_prefixes']])
    newm = np.zeros((len(y), Xm.shape[1]), dtype=np.float32)
    for i, name in enumerate(b_names):
        rows = np.where(fidx == i)[0]
        s = m_off[name]
        assert int(m_nwin[name]) == len(rows), (name, m_nwin[name], len(rows))
        newm[rows] = Xm[s:s + len(rows)]
    return Xb, newm, y, fidx, fsplits, pref


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--morph', required=True)
    ap.add_argument('--morph2', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Xb, Xm, y, fidx, fsplits, pref = align_two(args.base, args.morph)
    _, Xm2, _, _, _, _ = align_two(args.base, args.morph2, key='X_morph2')
    win_split = fsplits[fidx]
    tr = win_split == 'train'
    va = win_split == 'val'
    assert not (win_split[tr | va] == 'test').any()
    assert int((win_split == 'test').sum()) == 28305
    print(f'train {tr.sum()} val {va.sum()} test not indexed; morph {Xm.shape} morph2 {Xm2.shape}',
          flush=True)

    sets = {
        'morph224': Xm,
        'morph2_166': Xm2,
        'morph+morph2': np.concatenate([Xm, Xm2], axis=1),
        'base+morph+morph2': np.concatenate([Xb, Xm, Xm2], axis=1),
    }
    groups = pref[fidx][tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), y[tr], groups=groups))
    res = {'scope': 'train 5-fold by prefix; val reported; test never indexed', 'oof': {}, 'val': {}}

    def oof_prob(Xf, mname):
        prob = np.zeros((int(tr.sum()), 6))
        classes = None
        Xt = Xf[tr]
        for k, (ti, vi) in enumerate(splits):
            m = clf(mname).fit(Xt[ti], y[tr][ti])
            prob[vi] = m.predict_proba(Xt[vi])
            classes = m.classes_
        return prob, classes   # 注意：argmax 给的是列号，要映射回标签 1..6

    plan = [('morph224', 'logreg'), ('morph2_166', 'logreg'),
            ('morph+morph2', 'logreg'), ('morph+morph2', 'hgb'),
            ('base+morph+morph2', 'logreg')]
    probs, classes = {}, None
    for fname, mname in plan:
        prob, cls = oof_prob(sets[fname], mname)
        probs[f'{fname}_{mname}'] = prob
        classes = cls
        r = metrics(y[tr], cls[prob.argmax(axis=1)])
        res['oof'][f'{fname}_{mname}'] = r
        print(f'{fname}+{mname}: OOF BA {r["ba"]:.4f} spsw {r["spsw_recall"]:.3f}', flush=True)

    # 分块投票：morph224 与 morph2 的 logreg 概率平均
    vote = 0.5 * probs['morph224_logreg'] + 0.5 * probs['morph2_166_logreg']
    r = metrics(y[tr], classes[vote.argmax(axis=1)])
    res['oof']['vote(morph224,morph2)_logreg'] = r
    print(f'vote: OOF BA {r["ba"]:.4f} spsw {r["spsw_recall"]:.3f}', flush=True)

    best = max(res['oof'].items(), key=lambda kv: kv[1]['ba'])
    res['selected'] = {'config': best[0], 'oof_ba': best[1]['ba'],
                       'baseline_r21': 0.5415839596071644,
                       'improved': bool(best[1]['ba'] > 0.5415839596071644 + 1e-9)}
    # val：按选中配置
    cfg = best[0]
    if cfg.startswith('vote'):
        X1 = sets['morph224'][tr]; X2 = sets['morph2_166'][tr]
        p1 = clf('logreg').fit(X1, y[tr]).predict_proba(sets['morph224'][va])
        p2 = clf('logreg').fit(X2, y[tr]).predict_proba(sets['morph2_166'][va])
        pv = 0.5 * p1 + 0.5 * p2
    else:
        fname, mname = cfg.rsplit('_', 1)
        m = clf(mname).fit(sets[fname][tr], y[tr])
        pv = m.predict_proba(sets[fname][va])
    res['val'][cfg] = metrics(y[va], classes[pv.argmax(axis=1)])
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'tuev_opt3.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected'], 'val_ba': res['val'][cfg]['ba'],
                      'val_spsw': res['val'][cfg]['spsw_recall'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
