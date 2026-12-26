#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_feet_tongue.py — BCIC-IV-2a **dev-only**：feet/tongue 专项（test 07–09 不读）。

目标：4 类里 feet/tongue 是短板（test 一次性 08–09 BA .5825，见 exp132）。本脚本只在
**dev sub01–06** 上验三件事：Cz/CPz 邻近导 Laplacian 重参考、频带比、分频带协方差切空间
（含原型分类器）——对应长期计划 (1)。

## 预注册（跑之前写死）

- 数据：dev sub01–06（`X.npy` 22 导 × 1001 @250 Hz）；**断言 subj ≤ 6**，test 07–09 不读；
- Task A（主）：**feet(2) vs tongue(3)** 二分类，LOSO（留一被试）；
- Task B（次）：4 类，同样 LOSO，看这套特征对整体 dev BA 的作用（对照既往 dev .4997）；
- 特征：
  - `bp110`：22 导 × 5 频带 log 功率（基线）；
  - `lap16`：Cz 与 CPz-替代（数据无 CPz，用 CP1/CP2 均值代表 CPz 位置）
    各 5 频带 log 功率 + 3 个频带比（θ/α、α/β、(δ+θ)/(α+β)）= 16；
    Laplacian：邻导均值减去中心导；Cz 邻 = FC1,FC2,C1,C2,CP1,CP2；CPz 邻 = C1,C2,CP1,CP2,P1,P2；
  - `tan_mu` / `tan_beta`：8–13 / 13–30 Hz 全 22 导协方差切空间（253 维/带）；
  - `proto`：在切空间上做类原型（每类均值）最近邻（Euclidean），不看训练分布；
- 模型：LDA(lsqr, shrinkage) / logreg(C=1, balanced)；
- 变体（预注册 10 条）：bp110(lda/logreg)、lap16(lda/logreg)、bp110+lap16(lda)、
  tan_mu(lda)、tan_mu_beta(lda)、lap16+tan_mu(lda)、tan_mu(proto)、tan_mu_beta(proto)；
- 指标：BA / AUC / Kappa / 逐类 recall / 逐被试 BA；阈值固定；
- **不做任何 test 评估**；EA（按被试白化，transductive）作为单独标注的变体，不混入零样本口径。

用法：`uv run --extra science python tools/bcic2a_feet_tongue.py --out runs/exp135-bcic2a-feet-tongue-20261113/dev.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'pipelines'))
from tools.bcic2a_rf import load, bandpower_trials  # noqa: E402
from pipelines.primitives import bandpass_epochs  # noqa: E402

FS = 250.0
DEV = [1, 2, 3, 4, 5, 6]
CH = ['Fz', 'FC3', 'FC1', 'FC2', 'FC4', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6',
      'CP3', 'CP1', 'CP2', 'CP4', 'P1', 'Pz', 'P2', 'PO7', 'PO3', 'PO4']
IDX = {n: i for i, n in enumerate(CH)}
CZ_NEI = ['FC1', 'FC2', 'C1', 'C2', 'CP1', 'CP2']
CPZ_NEI = ['C1', 'C2', 'P1', 'P2']  # 数据无 CPz：中心用 (CP1+CP2)/2 代替，邻导不含自身
MU, BETA = (8.0, 13.0), (13.0, 30.0)
BANDS = [('delta', 1.0, 4.0), ('theta', 4.0, 8.0), ('alpha', 8.0, 13.0),
         ('beta', 13.0, 30.0), ('gamma', 30.0, 45.0)]


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced'))


def lap_signal(X, center, neighbors):
    nbr = X[:, [IDX[n] for n in neighbors], :].mean(axis=1)
    return X[:, IDX[center], :] - nbr


def lap_feats(X):
    """Cz 与 CPz-替代的 Laplacian：5 log 频带功率 + 3 频带比。"""
    out = []
    from scipy.signal import welch
    cpz = 0.5 * (X[:, IDX['CP1'], :] + X[:, IDX['CP2'], :]) - X[:, [IDX[n] for n in CPZ_NEI], :].mean(axis=1)
    for sig in (lap_signal(X, 'Cz', CZ_NEI), cpz):
        f, p = welch(sig, fs=FS, nperseg=256, noverlap=128, axis=-1)
        bp = np.stack([p[:, (f >= lo) & (f < hi)].mean(axis=-1) for _, lo, hi in BANDS], axis=1)
        logbp = np.log10(np.maximum(bp, 1e-20))
        d, th, al, be = bp[:, 0], bp[:, 1], bp[:, 2], bp[:, 3]
        eps = 1e-20
        ratios = np.stack([th / (al + eps), al / (be + eps), (d + th) / (al + be + eps)], axis=1)
        out.extend([logbp, ratios])
    return np.concatenate(out, axis=1).astype(np.float32)


def tangent(covs):
    n, ch, _ = covs.shape
    iu = np.triu_indices(ch)
    w = np.full(len(iu[0]), np.sqrt(2.0))
    w[iu[0] == iu[1]] = 1.0
    out = np.empty((n, len(iu[0])), dtype=np.float32)
    for i in range(n):
        ev, evec = np.linalg.eigh(covs[i])
        out[i] = ((evec * np.log(np.maximum(ev, 1e-12))) @ evec.T)[iu] * w
    return out


def covs_from(X):
    z = X - X.mean(axis=-1, keepdims=True)
    c = np.einsum('nct,ndt->ncd', z, z) / (X.shape[-1] - 1)
    reg = 1e-6 * np.maximum(np.trace(c, axis1=1, axis2=2) / c.shape[1], 1e-20)
    return c + reg[:, None, None] * np.eye(c.shape[1])[None]


def ea_by_subject(X, subj):
    out = X.copy()
    for s in np.unique(subj):
        idx = np.where(subj == s)[0]
        c = np.zeros((X.shape[1], X.shape[1]))
        for i in idx:
            z = X[i]
            c += z @ z.T / z.shape[1]
        c /= len(idx)
        c += 1e-6 * np.eye(c.shape[0])
        w, V = np.linalg.eigh(c)
        W = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-9))) @ V.T
        out[idx] = np.einsum('cd,ndt->nct', W, X[idx])
    return out


def metrics(y, p, prob=None):
    out = {'n': int(len(y)), 'ba': float(balanced_accuracy_score(y, p)),
           'kappa': float(cohen_kappa_score(y, p)),
           'weighted_f1': float(f1_score(y, p, average='weighted'))}
    labels = sorted(set(y.tolist()))
    out['recall'] = [float(recall_score(y, p, labels=[k], average='macro', zero_division=0))
                     for k in labels]
    if prob is not None and len(labels) == 2 and np.isfinite(prob).all():
        out['auc'] = float(roc_auc_score(y, prob))
    return out


def proto_predict(Xtr, ytr, Xte):
    """类原型最近邻（切空间 Euclidean）。"""
    cent = np.stack([Xtr[ytr == c].mean(axis=0) for c in sorted(set(ytr.tolist()))])
    d = ((Xte[:, None, :] - cent[None]) ** 2).sum(axis=-1)
    cls = np.array(sorted(set(ytr.tolist())))
    return cls[d.argmin(axis=1)]


def run_task(feats: dict, y, subj, task: str):
    """LOSO；feats: name -> (n, d) 或 (n, d) with 'proto' prefix 走原型。"""
    res = {}
    for name, F in feats.items():
        pred = np.empty(len(y), dtype=int)
        prob = np.full(len(y), np.nan)
        used_prob = not name.endswith('_proto')
        sub_ba = []
        for s in DEV:
            tr = np.where(subj != s)[0]
            te = np.where(subj == s)[0]
            if name.endswith('_proto'):
                pred[te] = proto_predict(F[tr], y[tr], F[te])
            else:
                kind = 'logreg' if name.endswith('_logreg') else 'lda'
                mdl = clf(kind)
                mdl.fit(F[tr], y[tr])
                pred[te] = mdl.predict(F[te])
                if task == 'binary' and len(mdl.classes_) == 2:
                    prob[te] = mdl.predict_proba(F[te])[:, 1]
            sub_ba.append(float(balanced_accuracy_score(y[te], pred[te])))
        m = metrics(y, pred, prob if (task == 'binary' and used_prob) else None)
        m['subject_ba'] = sub_ba
        m['subject_ba_mean'] = float(np.mean(sub_ba))
        m['subject_ba_std'] = float(np.std(sub_ba))
        res[name] = m
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    X, y, subj = load()
    m = np.isin(subj, DEV)
    X, y, subj = X[m], y[m], subj[m]
    assert subj.max() <= 6, f'test subject 漏进来了: {sorted(set(subj.tolist()))}'
    print('dev trials', X.shape, {c: int((y == c).sum()) for c in range(4)}, flush=True)

    bp = bandpower_trials(X).reshape(len(X), -1)
    lap = lap_feats(X)
    mu = bandpass_epochs(X.astype(np.float64), FS, MU).astype(np.float32)
    be = bandpass_epochs(X.astype(np.float64), FS, BETA).astype(np.float32)
    tan_mu = tangent(covs_from(mu.astype(np.float64)))
    tan_be = tangent(covs_from(be.astype(np.float64)))
    print('features', bp.shape, lap.shape, tan_mu.shape, flush=True)

    # EA 变体（transductive，按被试白化后重算 mu/beta 切空间）
    mu_ea, be_ea = ea_by_subject(mu, subj), ea_by_subject(be, subj)
    tan_mu_ea = tangent(covs_from(mu_ea.astype(np.float64)))
    tan_be_ea = tangent(covs_from(be_ea.astype(np.float64)))

    feats_bin = {
        'bp110_lda': bp, 'bp110_logreg': bp,
        'lap16_lda': lap, 'lap16_logreg': lap,
        'bp110_lap16_lda': np.concatenate([bp, lap], axis=1),
        'tan_mu_lda': tan_mu,
        'tan_mu_beta_lda': np.concatenate([tan_mu, tan_be], axis=1),
        'lap16_tan_mu_lda': np.concatenate([lap, tan_mu], axis=1),
        'tan_mu_proto': tan_mu,
        'tan_mu_beta_proto': np.concatenate([tan_mu, tan_be], axis=1),
        'tan_mu_ea_lda': tan_mu_ea,
        'tan_mu_beta_ea_lda': np.concatenate([tan_mu_ea, tan_be_ea], axis=1),
    }

    rng = np.random.default_rng(20261113)
    out = {'schema': 'bcic2a_feet_tongue/v1', 'dev_subjects': DEV, 'test_read': False,
           'protocol': {'features': list(feats_bin), 'threshold': 'model default',
                        'note': 'dev-only; test 07–09 not read'}}

    # Task A：feet vs tongue
    mb = np.isin(y, [2, 3])
    yb = (y[mb] == 3).astype(int)   # 0=feet, 1=tongue
    sb, Xb = subj[mb], {k: v[mb] for k, v in feats_bin.items()}
    print('binary trials', len(yb), 'feet', int((yb == 0).sum()), 'tongue', int((yb == 1).sum()), flush=True)
    out['feet_vs_tongue'] = run_task(Xb, yb, sb, 'binary')

    # Task B：4 类（只跑有代表性的 4 条）
    sel4 = {k: feats_bin[k] for k in ('bp110_lda', 'bp110_lap16_lda', 'lap16_tan_mu_lda',
                                      'tan_mu_beta_lda', 'tan_mu_ea_lda')}
    out['four_class'] = run_task(sel4, y, subj, 'multi')

    # 逐被试头对头（feet/tongue）
    a, b = out['feet_vs_tongue']['bp110_lda'], out['feet_vs_tongue']['lap16_lda']
    out['head_to_head'] = {'bp110_lda_ba': a['ba'], 'lap16_lda_ba': b['ba'],
                           'delta_pp': round(100 * (b['ba'] - a['ba']), 2)}
    out['runtime_s'] = round(time.time() - t0, 1)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')

    print('\n== feet vs tongue (LOSO dev) ==')
    for k, v in sorted(out['feet_vs_tongue'].items(), key=lambda kv: -kv[1]['ba']):
        print(f"  {k:22s} BA={v['ba']:.4f} AUC={v.get('auc', float('nan')):.4f} "
              f"K={v['kappa']:.4f} rec={np.round(v['recall'], 3)}")
    print('== 4 类 ==')
    for k, v in sorted(out['four_class'].items(), key=lambda kv: -kv[1]['ba']):
        print(f"  {k:22s} BA={v['ba']:.4f} K={v['kappa']:.4f} rec={np.round(v['recall'], 3)}")
    print('wrote', args.out, 'in', out['runtime_s'], 's', flush=True)


if __name__ == '__main__':
    main()
