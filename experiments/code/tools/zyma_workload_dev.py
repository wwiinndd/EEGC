#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_workload_dev.py — Zyma Workload **开发/稳定性**实验（只用 LOSO-31，绝不碰 test 31–35）。

背景：正式协议 run（exp133）显示主瓶颈是跨被试 offset：LOSO-31 .6613，21/36 被试两文件落在
同一侧（p_rest > p_task 也常见）。本脚本只检验一件事：**无标签归一化**（被试内/文件内 z）
能否把这个 offset 去掉。归一化只用特征、不用标签，属于 transductive 预处理。

## 预注册（跑之前写死）

- 评价集：**LOSO-31（sub-00…30，62 文件）**；test 31–35 已用完，本脚本**不读取 test 标签**；
- 归一化三档：`none` / `subj`（该被试全部 118 窗）/ `file`（该文件 59 窗），都是逐维 z；
- 特征四组（来自 exp133 缓存）：bp95 / bp247 / tan5 / bp247_tan5；
- 模型：LDA(lsqr, shrinkage auto)；stage 1 用 LDA 全扫 4×3，stage 2 对 top-3 加 logreg；
- 聚合：文件级 = 窗概率均值；
- 指标：BA / AUC / 被试 BA 均值 / 「两文件都判对」被指数；
- **不做任何阈值调整**（阈值固定 .5）；选择的乐观性在笔记里注明。

用法：`uv run --extra science python tools/zyma_workload_dev.py --cache runs/exp133-zyma-workload-20261113/features.npz --out runs/exp134-zyma-workload-dev-20261113/dev.json`
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ['bp95', 'bp247', 'tan5', 'bp247_tan5']
NORMS = ['none', 'subj', 'file']
POOL = list(range(0, 31))   # LOSO-31；test 31–35 不参与


def make_clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced', tol=1e-3))


def load(cache: Path):
    d = np.load(cache)
    names = [k[2:] for k in d.files if k.startswith('X_')]
    fsubj = d['file_subject'].astype(int)
    flab = d['file_label'].astype(int)
    fnwin = d['file_nwin'].astype(int)
    fname = [str(x) for x in d['file_names']]
    n_file = len(fsubj)
    X = {n: d['X_' + n] for n in names}
    off = np.concatenate([[0], np.cumsum(fnwin)])
    owner = np.repeat(np.arange(n_file), fnwin)
    return X, fsubj, flab, fnwin, fname, off, owner


def normalize(X, mode, fsubj, fnwin, off, owner):
    """逐维无标签 z：none / subj / file。"""
    if mode == 'none':
        return X
    out = X.copy()
    z = np.ones((len(out), 1))
    keys = fsubj if mode == 'subj' else np.arange(len(fsubj))
    for k in np.unique(keys):
        idx = np.where(keys == k)[0]
        rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in idx])
        mu = out[rows].mean(axis=0, keepdims=True)
        sd = out[rows].std(axis=0, keepdims=True) + 1e-9
        out[rows] = (out[rows] - mu) / sd
    del z
    return out


def loso(X, y_win, fsubj, flab, fnwin, off, model, pool):
    """LOSO：逐被试训练（窗级）→ 窗概率 → 文件级均值。返回逐文件 prob 与标签。"""
    probs = np.full(len(fsubj), np.nan)
    for s in pool:
        m_te = fsubj == s
        m_tr = np.isin(fsubj, [x for x in pool if x != s])
        rows_tr = np.concatenate([np.arange(off[i], off[i + 1]) for i in np.where(m_tr)[0]])
        rows_te = np.concatenate([np.arange(off[i], off[i + 1]) for i in np.where(m_te)[0]])
        if len(np.unique(y_win[rows_tr])) < 2:
            continue
        clf = make_clf(model)
        clf.fit(X[rows_tr], y_win[rows_tr])
        p = clf.predict_proba(X[rows_te])[:, 1]
        pos = 0
        for i in np.where(m_te)[0]:
            probs[i] = p[pos:pos + fnwin[i]].mean()
            pos += fnwin[i]
    m = np.isin(fsubj, pool)
    yt, pt = flab[m], probs[m]
    sub_ba = [balanced_accuracy_score(flab[fsubj == s], (probs[fsubj == s] >= .5).astype(int))
              for s in pool]
    return {
        'n_files': int(m.sum()),
        'ba': float(balanced_accuracy_score(yt, (pt >= .5).astype(int))),
        'auc': float(roc_auc_score(yt, pt)),
        'subject_ba_mean': float(np.mean(sub_ba)),
        'subject_ba_std': float(np.std(sub_ba)),
        'n_subjects_perfect': int(sum(1 for b in sub_ba if b == 1.0)),
        'n_subjects_chance': int(sum(1 for b in sub_ba if b == 0.5)),
    }, probs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stage2-top', type=int, default=3)
    args = ap.parse_args(argv)
    t0 = time.time()

    X, fsubj, flab, fnwin, fname, off, owner = load(Path(args.cache))
    y_win = flab[owner]
    print(f'{len(fname)} files; pool LOSO-31', flush=True)

    result = {'schema': 'zyma_workload_dev/v1',
              'protocol': {'pool': POOL, 'test_used': False, 'norms': NORMS,
                           'features': FEATURES, 'threshold': 0.5,
                           'note': 'test 31–35 已在 exp133 用掉；本脚本不读 test' },
              'stage1_lda': [], 'stage2_logreg': []}

    normed = {m: {f: normalize(X[f], m, fsubj, fnwin, off, owner) for f in FEATURES} for m in NORMS}
    for m in NORMS:
        for f in FEATURES:
            r, _ = loso(normed[m][f], y_win, fsubj, flab, fnwin, off, 'lda', POOL)
            r.update({'norm': m, 'features': f, 'model': 'lda'})
            result['stage1_lda'].append(r)
            print(f"  LDA {m:4s} {f:12s} BA={r['ba']:.4f} AUC={r['auc']:.4f} "
                  f"perfect={r['n_subjects_perfect']}/31", flush=True)

    top = sorted(result['stage1_lda'], key=lambda r: -r['ba'])[:args.stage2_top]
    for r0 in top:
        r, _ = loso(normed[r0['norm']][r0['features']], y_win, fsubj, flab, fnwin, off,
                    'logreg', POOL)
        r.update({'norm': r0['norm'], 'features': r0['features'], 'model': 'logreg'})
        result['stage2_logreg'].append(r)
        print(f"  LOGREG {r0['norm']:4s} {r0['features']:12s} BA={r['ba']:.4f} "
              f"AUC={r['auc']:.4f}", flush=True)

    base = [r for r in result['stage1_lda'] if r['norm'] == 'none' and r['features'] == 'bp95'][0]
    result['baseline_check'] = {'formal_loso31_ba': 0.6612903225806451, 'dev_none_bp95_lda_ba': base['ba']}
    result['runtime_s'] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    print('wrote', args.out, 'in', result['runtime_s'], 's', flush=True)


if __name__ == '__main__':
    main()
