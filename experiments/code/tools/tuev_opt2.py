#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_opt2.py — TUEV 同协议 **dev 优化第二轮**：用形态特征救 spsw。

背景：R10 基线 OOF BA .4904（bp80_shape+logreg），spsw recall .108；
R11 决策层手段（上下文/类权重/两阶段）全部失败 → 本轮只换**表示**：
  - `morph224`：5 s 窗内「全长 + 中心 1 s」两区域的逐导形态特征（exp161 缓存）；
  - `base128`：exp143 的频带/谱形特征（按文件对齐行序）；
  - `base+morph`：拼接；`morph + bp80`、`base + center-only morph` 等对照。

评估：train 286 文件内 5 折（按前缀分组）OOF；val 73 文件只报；**test 158 文件（28,305 窗）从不索引**。
判定：OOF BA 是否超 R10 的 .4904。

用法：uv run --extra science python tools/tuev_opt2.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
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
    if kind == 'hgb':
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                              class_weight='balanced', random_state=20261114)
    return ExtraTreesClassifier(n_estimators=300, max_features='sqrt', min_samples_leaf=2,
                                class_weight='balanced_subsample', n_jobs=-1,
                                random_state=20261114)


def align(base_npz, morph_npz):
    b = np.load(base_npz); m = np.load(morph_npz)
    b_names = [str(x) for x in b['file_names']]
    m_names = [str(x) for x in m['file_names']]
    m_nwin = dict(zip(m_names, m['nwin']))
    assert len(b_names) == len(m_names), (len(b_names), len(m_names))
    Xb = np.concatenate([b['X_bp80'], b['X_se16'], b['X_slope16'], b['X_tot16']], axis=1)
    Xm = m['X_morph']
    # morph 是按完成顺序拼接的 → 用累计窗口数做映射
    m_off, off = {}, 0
    for name, n in zip(m_names, m['nwin']):
        m_off[name] = off; off += int(n)
    y = b['y'].astype(int)
    fidx = b['file_idx'].astype(int)
    fsplits = np.array([str(s) for s in b['file_splits']])
    pref = np.array([str(p) for p in b['file_prefixes']])
    new_morph = np.zeros((len(y), Xm.shape[1]), dtype=np.float32)
    for i, name in enumerate(b_names):
        assert int(m_nwin[name]) == int(b['file_nwin'][i]), (name, m_nwin[name], b['file_nwin'][i])
        s = m_off[name]
        rows = np.where(fidx == i)[0]
        new_morph[rows] = Xm[s:s + len(rows)]
    return Xb, new_morph, y, fidx, fsplits, pref


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--morph', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Xb, Xm, y, fidx, fsplits, pref = align(args.base, args.morph)
    Xm_center = Xm[:, 112:]          # 后 112 维 = center 区域
    win_split = fsplits[fidx]
    tr = win_split == 'train'
    va = win_split == 'val'
    assert not (win_split[tr | va] == 'test').any()
    assert int((win_split == 'test').sum()) == 28305
    print(f'train {tr.sum()} / val {va.sum()}; test not indexed; morph {Xm.shape}', flush=True)

    sets = {
        'base128': Xb,
        'morph224': Xm,
        'base+morph': np.concatenate([Xb, Xm], axis=1),
        'base+morph_center': np.concatenate([Xb, Xm_center], axis=1),
    }
    groups = pref[fidx][tr]
    splits = list(GroupKFold(n_splits=5).split(np.zeros(int(tr.sum())), y[tr], groups=groups))
    res = {'scope': 'train 5-fold by prefix; val reported; test never indexed', 'oof': {}, 'val': {}}
    plan = [('base128', ['logreg']), ('morph224', ['logreg', 'hgb']),
            ('base+morph', ['logreg', 'hgb']), ('base+morph_center', ['logreg'])]
    for fname, models in plan:
        Xf = sets[fname]
        for mname in models:
            oof = np.zeros(int(tr.sum()), dtype=int)
            Xt = Xf[tr]
            for k, (ti, vi) in enumerate(splits):
                m = clf(mname).fit(Xt[ti], y[tr][ti])
                oof[vi] = m.predict(Xt[vi])
                print(f'  {fname}+{mname} fold{k} BA '
                      f'{balanced_accuracy_score(y[tr][vi], oof[vi]):.4f}', flush=True)
            r = metrics(y[tr], oof)
            res['oof'][f'{fname}_{mname}'] = r
            print(f'{fname}+{mname}: OOF BA {r["ba"]:.4f} spsw {r["spsw_recall"]:.3f}', flush=True)
    best = max(res['oof'].items(), key=lambda kv: kv[1]['ba'])
    res['selected'] = {'config': best[0], 'oof_ba': best[1]['ba'],
                       'baseline_r10': 0.49040448866851444,
                       'improved': bool(best[1]['ba'] > 0.49040448866851444 + 1e-9)}
    fname, mname = best[0].rsplit('_', 1)
    m = clf(mname).fit(sets[fname][tr], y[tr])
    pv = m.predict(sets[fname][va])
    res['val'][best[0]] = metrics(y[va], pv)
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'tuev_opt2.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected'], 'val_ba': res['val'][best[0]]['ba'],
                      'val_spsw': res['val'][best[0]]['spsw_recall'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
