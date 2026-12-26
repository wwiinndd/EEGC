#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_mdd_conn.py — TDBrain **MDD 特异表示**（连通性/APF/相对功率）开发评估。

## 问题

scoreboard 已冻结：TDBrain 的 .8498 是「健康 vs 有病」轴（exp121：74% 其他诊断被判 MDD），
官方 MDD vs non-MDD 只有 .5601。本轮检验：**不做协方差切空间，改用 MDD 文献里的表示**
（wPLI 连通性、alpha 峰频、相对功率）能否在 **dev** 上改善 C/D 口径。

## 预注册（写死）

- **不碰 eval**：所有评估只用 exp116 的 `tr`（725 例，725 例中的子集按口径再取）；
  5 折 GroupKFold（按被试 id，TDBrain 每例一被试）；
- **四口径**（与冻结决定一致）：
  - A：MDD vs HEALTHY（490 全量，dev 子集 ~343）
  - B：HEALTHY vs 其它所有诊断（1036，dev ~725）
  - C：官方 MDD vs non-MDD（1036，dev ~725）
  - D：MDD vs 其它诊断（剔 HEALTHY，857，dev ~600）
- 特征块（全部来自 exp137 缓存）：
  - `bp`（130，基线，exp116）；
  - `apf`：26 导峰频 + 26 突显度 + 6 聚合（均值/标准差/中位/极差/众数附近） = 58；
  - `cog`：每导 alpha 频带(7–13 Hz)功率加权重心频率 + 6 聚合 = 32；
  - `wpli_graph`：每 band 每导平均 wPLI（26×5=130）+ 每 band 全局均值（5）= 135；
  - `wpli_full`：5 × 325 = 1625；
  - `relbp`：26 × 5 = 130；
- 组合（8 条）：`bp`、`bp+apf`、`apf`、`bp+wpli_graph`、`wpli_graph`、`bp+wpli_full`、
  `bp+apf+wpli_graph`、`bp+relbp`；
- 模型：logreg(C=1, balanced) / LDA(lsqr, shrinkage)；
- 指标：OOF BA / AUC；**报告全部组合**，不做“选最好再报”的评估（选择乐观性在笔记里说明）。

用法：`uv run --extra science python tools/tdbrain_mdd_conn.py --conn runs/exp137-tdbrain-conn-20261113/conn.npz --out runs/exp137-tdbrain-conn-20261113/mdd_conn.json`
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PARTS = Path('data/imports/tdbrain/participants.csv')
BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']
FREQS = np.arange(1.0, 45.5, 0.5)   # exp137 logpsd 的频点


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))


def apf_features(apf, prom):
    agg = lambda v: np.stack([np.nanmean(v, 1), np.nanstd(v, 1), np.median(v, 1),
                              np.percentile(v, 25, axis=1), np.percentile(v, 75, axis=1),
                              np.nanmax(v, 1) - np.nanmin(v, 1)], 1)
    return np.concatenate([apf, np.log10(np.maximum(prom, 1e-6)), agg(apf)], 1)


def cog_features(logpsd):
    m = (FREQS >= 7.0) & (FREQS <= 13.0)
    p = 10 ** logpsd[:, :, m]
    f = FREQS[m]
    cog = (p * f[None, None, :]).sum(-1) / (p.sum(-1) + 1e-30)
    agg = np.stack([cog.mean(1), cog.std(1), np.median(cog, 1),
                    np.percentile(cog, 25, axis=1), np.percentile(cog, 75, axis=1),
                    np.nanmax(cog, 1) - np.nanmin(cog, 1)], 1)
    return np.concatenate([cog, agg], 1)


def wpli_features(wpli):
    """wpli: (n_subj, 5, 26, 26) → (graph 135, full 1625)。"""
    n_subj, n_band, n_ch, _ = wpli.shape
    off = ~np.eye(n_ch, dtype=bool)
    graph_ch = np.stack([wpli[:, b][:, off].mean(1) for b in range(n_band)], 1)   # (n_subj, 5)
    graph_glob = wpli[:, :, off].mean(2)                                          # (n_subj, 5)
    full = np.stack([wpli[:, b][:, off] for b in range(n_band)], 1).reshape(n_subj, -1)
    return np.concatenate([graph_ch, graph_glob], 1), full


def oof_eval(X, y, groups, kind, n_splits=5):
    prob = np.zeros(len(y))
    pred = np.zeros(len(y), dtype=int)
    folds = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    for tr, te in folds:
        if len(np.unique(y[tr])) < 2:
            continue
        m = clf(kind)
        m.fit(X[tr], y[tr])
        prob[te] = m.predict_proba(X[te])[:, 1]
        pred[te] = m.predict(X[te])
    return {'ba': float(balanced_accuracy_score(y, pred)),
            'auc': float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else None,
            'n': int(len(y)), 'n_pos': int(y.sum()), 'folds': len(folds)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', default='runs/exp116-tdbrain-official-20261113/features.npz')
    ap.add_argument('--conn', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)

    ref = np.load(args.ref)
    ids = np.array([str(x) for x in ref['ids']])
    bp = ref['bp'].astype(np.float64)
    tr_idx = ref['tr']
    rows = {r['TDBRAIN_ID']: r for r in csv.DictReader(open(PARTS, encoding='utf-8'))}
    ind = np.array([rows[i]['indication'].strip().upper() for i in ids])

    conn = np.load(args.conn)
    cids = np.array([str(x) for x in conn['ids']])
    assert len(cids) == len(ids) and (cids == ids).all(), '缓存顺序与 exp116 不一致'
    apf_feat = apf_features(conn['apf'], conn['apf_prom'])
    cog_feat = cog_features(conn['logpsd'])
    graph, full = wpli_features(conn['wpli'])
    relbp = conn['relbp'].reshape(len(ids), -1)
    print('feature blocks', bp.shape, apf_feat.shape, cog_feat.shape, graph.shape, full.shape, flush=True)

    sets = {
        'bp': bp,
        'bp+apf': np.concatenate([bp, apf_feat], 1),
        'apf': np.concatenate([apf_feat, cog_feat], 1),
        'bp+wpli_graph': np.concatenate([bp, graph], 1),
        'wpli_graph': np.concatenate([graph, cog_feat], 1),
        'bp+wpli_full': np.concatenate([bp, full], 1),
        'bp+apf+wpli_graph': np.concatenate([bp, apf_feat, graph], 1),
        'bp+relbp': np.concatenate([bp, relbp], 1),
    }

    masks = {
        'A_mdd_vs_healthy': np.isin(ind, ['MDD', 'HEALTHY']),
        'B_healthy_vs_other': np.ones(len(ids), dtype=bool),
        'C_mdd_vs_nonmdd': np.ones(len(ids), dtype=bool),
        'D_mdd_vs_other_dx': (ind == 'MDD') | ((ind != 'MDD') & (ind != 'HEALTHY')),
    }

    def labels(name):
        if name == 'A_mdd_vs_healthy':
            return (ind == 'MDD').astype(int)
        if name == 'B_healthy_vs_other':
            return (ind != 'HEALTHY').astype(int)
        if name == 'C_mdd_vs_nonmdd':
            return (ind == 'MDD').astype(int)
        return (ind == 'MDD').astype(int)

    out = {'schema': 'tdbrain_mdd_conn/v1',
           'protocol': {'dev_only': True, 'eval_touched': False, 'dev_indices': 'exp116 tr',
                        'folds': 5, 'models': ['logreg', 'lda'], 'feature_sets': list(sets),
                        'note': '只评 exp116 的 tr 子集；eval 不读'},
           'labels_n': {k: int(v.sum()) for k, v in masks.items()},
           'results': {}}
    dev = np.zeros(len(ids), dtype=bool)
    dev[tr_idx] = True

    for name, mask in masks.items():
        m = mask & dev
        y = labels(name)[m]
        g = ids[m]
        out['results'][name] = {'n': int(m.sum()), 'n_pos': int(y.sum()), 'sets': {}}
        print(f'== {name}: n={m.sum()} pos={y.sum()}', flush=True)
        for sname, F in sets.items():
            for kind in ('logreg', 'lda'):
                r = oof_eval(F[m], y, g, kind)
                out['results'][name]['sets'][f'{sname}|{kind}'] = r
                print(f"   {sname:20s} {kind:6s} BA={r['ba']:.4f} AUC={r['auc']:.4f}", flush=True)

    # 汇总：每个口径最好 3 条（仅展示，不代表可复现的选择）
    out['best3'] = {name: sorted(v['sets'].items(), key=lambda kv: -kv[1]['ba'])[:3]
                    for name, v in out['results'].items()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('\nwrote', args.out, flush=True)


if __name__ == '__main__':
    main()
