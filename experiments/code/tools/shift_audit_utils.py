#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""shift_audit_utils.py — test 侧**无标签位移审计**的共享实现（见 notes/weak-datasets-test-shift-audit-prereg）。

只用特征，不用标签；不做任何选择。所有脚本都走这里的 `proxy_epsilon` / 统计工具，
保证三个数据集的 ε 口径一致：源域均值/方差标准化 → 二分类域判别器（logreg C=0.5, balanced）
→ 5 折分层 CV 的平均平衡错误率 ε；代理 A-distance = 2(1−2ε)。
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def logreg(C: float = 0.5):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=C, class_weight='balanced'))


def proxy_epsilon(Fs: np.ndarray, Ft: np.ndarray, seed: int = 0) -> dict:
    """源/目标域判别器的 5 折 CV ε 与代理 A-distance。标准化统计只用源域。"""
    mu, sd = Fs.mean(0), Fs.std(0) + 1e-9
    Z = np.vstack([(Fs - mu) / sd, (Ft - mu) / sd])
    z = np.r_[np.zeros(len(Fs), int), np.ones(len(Ft), int)]
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    errs = []
    for tr, te in skf.split(Z, z):
        m = logreg().fit(Z[tr], z[tr])
        errs.append(1.0 - balanced_accuracy_score(z[te], m.predict(Z[te])))
    eps = float(np.mean(errs))
    return {'eps': eps, 'proxy_A': 2 * (1 - 2 * eps), 'n_src': int(len(Fs)),
            'n_tgt': int(len(Ft))}


def quantiles(x, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict:
    x = np.asarray(x, dtype=float)
    return {f'q{int(q*100)}': float(np.quantile(x, q)) for q in qs} | {
        'mean': float(x.mean()), 'sd': float(x.std()), 'n': int(len(x))}
