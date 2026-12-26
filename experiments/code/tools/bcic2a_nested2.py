#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_nested2.py — BCIC-IV-2a **dev-only nested 第二轮**：把 EA/Laplacian 表示放进 plan 池。

背景：dev 最好 **.4997** 来自 `bcic2a_automl.py` 的 top-3 集成（5 个 plan：csp/csp_r4/tangent）。
上一轮（exp135）证明 feet/tongue 上 Laplacian+频带比只有 +0.9 pp、切空间+EA 最好 ——
但那些是**单配置** LOSO；本轮把它们做成**plan**放进同一个 nested 选择框架，检验
「表示池加 EA/lap 计划」能否把 dev top-3 推过 .4997。

## 预注册（跑之前写死）

- 数据：**dev sub01–06 only**（断言 `subj ≤ 6`）；test 07–09 不读；
- 外层：leave-one-dev-subject（6 折）；内层：3 折 GroupKFold（按 dev 被试）；
- 选择规则**与 .4997 完全一致**：内层平均 BA → top-3 → 外层 soft-vote；
  另报 `max`（内层第一名）、`top5` 作稳健性；
- plan 池（11 条，全部 train-fold 内拟合，无标签泄漏；EA 为按 session 的无标签白化）：
  - `csp_lda` / `csp_logreg`：EA(session) mu+beta 的 CSP；
  - `csp_r4_logreg`：CSP + R4 先验分数；
  - `tangent_lda` / `tangent_logreg`：EA 后 8–30 Hz 切空间；
  - `bp_lda` / `bp_logreg`：bp110（静态）；
  - `lap_lda` / `lap_logreg`：lap16（Cz/CPz-替代 Laplacian 的 5 频带功率 + 频带比）；
  - `csp_lap_logreg`：CSP + lap16；
  - `tan_lap_lda`：tangent + lap16；
  - `lapcsp_lda`：**在 2 导 Laplacian 信号上做 4 类 CSP**（feet/tongue 焦点计划）+ LDA；
- 指标：BA / Kappa / wF1；同时报**每个 plan 自己的外层 OOF BA**（无选择的诊断值）；
- 判定：top-3 ≥ .5197（= .4997 + 2 pp）才算“有实质提升”；否则记负结果。

用法：`uv run --extra science python tools/bcic2a_nested2.py --out runs/exp138-bcic2a-nested2-20261113/nested2.json`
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
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pipelines'))
from tools.bcic2a_rf import load, bandpower_trials, r_scores  # noqa: E402
from tools.bcic2a_opt3 import ea, csp_band  # noqa: E402
from tools.bcic2a_feet_tongue import lap_feats, lap_signal, CZ_NEI, CPZ_NEI, IDX  # noqa: E402
from pipelines.primitives import bandpass_epochs  # noqa: E402

FS = 250.0
DEV = [1, 2, 3, 4, 5, 6]


def clf(k):
    if k == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0))


def tangent(X):
    n, ch, T = X.shape
    iu = np.triu_indices(ch)
    out = np.empty((n, len(iu[0])))
    for i in range(n):
        C = X[i] @ X[i].T / T
        C += 1e-6 * np.eye(ch)
        w, V = np.linalg.eigh(C)
        logC = (V * np.log(np.maximum(w, 1e-9))) @ V.T
        out[i] = logC[iu]
    return out


def met(y, p):
    return {'ba': float(balanced_accuracy_score(y, p)), 'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted'))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)

    X, y, subj = load()
    m = np.isin(subj, DEV)
    X, y, subj = X[m], y[m], subj[m]
    assert subj.max() <= 6, f'test 漏进来: {sorted(set(subj.tolist()))}'
    rows = list(csv.DictReader(open('/home/argonaut/DataDisk/Action/BNCI2014_001/meta.csv',
                                    encoding='utf-8')))
    sess = np.array([r['session'] for r in rows])[m]
    groups = np.array([f'{s}_{t}' for s, t in zip(subj, sess)])

    mu = ea(bandpass_epochs(X.astype(np.float64), FS, (8, 13)).astype(np.float32), groups)
    be = ea(bandpass_epochs(X.astype(np.float64), FS, (13, 30)).astype(np.float32), groups)
    wide = ea(bandpass_epochs(X.astype(np.float64), FS, (8, 30)).astype(np.float32), groups)
    R = r_scores(bandpower_trials(X))
    bp = bandpower_trials(X).reshape(len(X), -1)
    tang = tangent(wide)
    lap = lap_feats(X)
    # 2 导 Laplacian 的 mu/beta 信号（feet/tongue 焦点计划用）
    cz = lap_signal(X, 'Cz', CZ_NEI)
    cpz = 0.5 * (X[:, IDX['CP1'], :] + X[:, IDX['CP2'], :]) - X[:, [IDX[n] for n in CPZ_NEI], :].mean(axis=1)
    lap2 = np.stack([cz, cpz], axis=1)
    lap_mu = bandpass_epochs(lap2.astype(np.float64), FS, (8, 13)).astype(np.float32)
    lap_be = bandpass_epochs(lap2.astype(np.float64), FS, (13, 30)).astype(np.float32)
    print('features ready', bp.shape, lap.shape, tang.shape, lap_mu.shape, flush=True)

    plans = ['csp_lda', 'csp_logreg', 'csp_r4_logreg', 'tangent_lda', 'tangent_logreg',
             'bp_lda', 'bp_logreg', 'lap_lda', 'lap_logreg', 'csp_lap_logreg',
             'tan_lap_lda', 'lapcsp_lda']

    def get(pid, tr, te):
        if pid.startswith('csp'):
            A, B = csp_band(mu, tr, te, y)
            C, D = csp_band(be, tr, te, y)
            a, b = np.concatenate([A, C], 1), np.concatenate([B, D], 1)
            if pid == 'csp_r4_logreg':
                a, b = np.concatenate([a, R[tr]], 1), np.concatenate([b, R[te]], 1)
            if pid == 'csp_lap_logreg':
                a, b = np.concatenate([a, lap[tr]], 1), np.concatenate([b, lap[te]], 1)
            kind = 'logreg' if 'logreg' in pid else 'lda'
            return a, b, kind
        if pid.startswith('lapcsp'):
            A, B = csp_band(lap_mu, tr, te, y)
            C, D = csp_band(lap_be, tr, te, y)
            return (np.concatenate([A, C], 1), np.concatenate([B, D], 1), 'lda')
        if pid == 'tangent_lda':
            return tang[tr], tang[te], 'lda'
        if pid == 'tangent_logreg':
            return tang[tr], tang[te], 'logreg'
        if pid == 'bp_lda':
            return bp[tr], bp[te], 'lda'
        if pid == 'bp_logreg':
            return bp[tr], bp[te], 'logreg'
        if pid == 'lap_lda':
            return lap[tr], lap[te], 'lda'
        if pid == 'lap_logreg':
            return lap[tr], lap[te], 'logreg'
        if pid == 'tan_lap_lda':
            return (np.concatenate([tang[tr], lap[tr]], 1),
                    np.concatenate([tang[te], lap[te]], 1), 'lda')
        raise KeyError(pid)

    outer = GroupKFold(n_splits=6)
    ens = {k: np.zeros((len(y), 4)) for k in ('max', 'top3', 'top5')}
    solo = {p: np.zeros((len(y), 4)) for p in plans}
    inner_scores = []
    for fi, (a, b) in enumerate(outer.split(X, y, subj)):
        inner = GroupKFold(n_splits=3)
        sc = {k: [] for k in plans}
        for ia, ib in inner.split(X[a], y[a], subj[a]):
            for p in plans:
                A, B, kind = get(p, a[ia], a[ib])
                mdl = clf(kind); mdl.fit(A, y[a][ia])
                sc[p].append(balanced_accuracy_score(y[a][ib], mdl.predict(B)))
        means = {k: float(np.mean(v)) for k, v in sc.items()}
        order = sorted(means, key=means.get, reverse=True)
        inner_scores.append({'fold': fi, 'outer_subject': int(subj[b][0]), 'means': means,
                             'top3': order[:3], 'top5': order[:5]})
        probs = {}
        for p in plans:
            A, B, kind = get(p, a, b)
            mdl = clf(kind); mdl.fit(A, y[a])
            probs[p] = mdl.predict_proba(B)
            solo[p][b] = probs[p]
        ens['max'][b] = probs[order[0]]
        ens['top3'][b] = np.mean([probs[p] for p in order[:3]], axis=0)
        ens['top5'][b] = np.mean([probs[p] for p in order[:5]], axis=0)
        print(f'fold {fi + 1} outer subj {int(subj[b][0])} top3 {order[:3]}', flush=True)

    out = {'schema': 'bcic2a_nested2/v1', 'dev_subjects': DEV, 'test_read': False,
           'n': int(len(y)), 'plans': plans,
           'protocol': 'outer leave-one-dev-subject 6-fold; inner 3-fold GroupKFold; '
                       'selection=inner mean BA; test untouched',
           'ensembles': {k: met(y, v.argmax(1)) for k, v in ens.items()},
           'solo_outer': {p: met(y, v.argmax(1)) for p, v in solo.items()},
           'inner_scores': inner_scores}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('\n== ensembles ==')
    for k, v in out['ensembles'].items():
        print(f"  {k:6s} BA={v['ba']:.4f} K={v['kappa']:.4f} wF1={v['weighted_f1']:.4f}")
    print('== solo (outer OOF, no selection) ==')
    for k, v in sorted(out['solo_outer'].items(), key=lambda kv: -kv[1]['ba']):
        print(f"  {k:16s} BA={v['ba']:.4f} K={v['kappa']:.4f}")
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()
