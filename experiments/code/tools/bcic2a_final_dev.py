#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_final_dev.py — BCIC-IV-2a 同协议 **dev-only** 收口轮。

1. 复核 R16 的固定配置 **CSP(8–30)+RBF-SVM**（v1.4 起为 test 时的固定口径）并把
   被试级 bootstrap CI 算出来；
2. 尝试最后两个方向：**CSP+切空间拼接 + SVM**（分量 2/4/6，C 1/2/5）、**CSP+切空间+SVM 的频带组合**；
3. 若都不超过 .3800 → BCIC dev gate 关闭。

train A01–A05 LOSO；val A06–A07 只报；**test A08–A09 不加载**。

用法：uv run --extra science python tools/bcic2a_final_dev.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh as sp_eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bcic2a_csbrain_protocol import (TRAIN, VAL, TEST, block_cov, load, preprocess,  # noqa: E402
                                           tangent)

BANDS = {'wide': (8, 30), 'mu': (8, 13), 'beta': (13, 30)}
RNG = np.random.RandomState(20261114)


def band(X, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], btype='bandpass', fs=200.0, output='sos'), X, axis=-1)


def csp_filters(X, y, comps):
    z = X - X.mean(axis=-1, keepdims=True)
    out = []
    for c in range(4):
        cls, oth = np.where(y == c)[0], np.where(y != c)[0]
        Cc = np.einsum('nct,ndt->cd', z[cls], z[cls]) / (z.shape[2] - 1) / len(cls)
        Co = np.einsum('nct,ndt->cd', z[oth], z[oth]) / (z.shape[2] - 1) / len(oth)
        ev, V = sp_eigh(Cc, Cc + Co)
        order = np.argsort(ev)[::-1]
        k = max(1, comps // 2)
        out.append(V[:, order[:k]]); out.append(V[:, order[-k:]])
    return out


def csp_feat(X, filters):
    cols = []
    for W in filters:
        p = np.einsum('ck,nct->nkt', W, X)
        cols.append(np.log(np.maximum(p.var(axis=-1), 1e-12)))
    return np.concatenate(cols, axis=1)


def svm(C=2.0):
    return make_pipeline(StandardScaler(), SVC(kernel='rbf', C=C, gamma='scale',
                                               class_weight='balanced', probability=True,
                                               random_state=20261113))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X, y, subj, sess, _ = load()
    assert not set(subj.tolist()) & set(TEST)
    Xp = preprocess(X)
    sig = {b: band(Xp, lo, hi) for b, (lo, hi) in BANDS.items()}
    tr_mask = np.isin(subj, TRAIN)
    va_mask = np.isin(subj, VAL)
    idx_tr_all = np.where(tr_mask)[0]

    def feats(name, comps, idx_tr, idx_te):
        if name == 'csp':
            f = csp_filters(sig['wide'][idx_tr], y[idx_tr], comps)
            return csp_feat(sig['wide'][idx_tr], f), csp_feat(sig['wide'][idx_te], f)
        if name == 'csp_tan':
            f = csp_filters(sig['wide'][idx_tr], y[idx_tr], comps)
            a = np.concatenate([csp_feat(sig['wide'][idx_tr], f),
                                tangent(block_cov(sig['wide'][idx_tr]))], axis=1)
            b = np.concatenate([csp_feat(sig['wide'][idx_te], f),
                                tangent(block_cov(sig['wide'][idx_te]))], axis=1)
            return a, b
        if name == 'csp_mu_beta':
            f1 = csp_filters(sig['mu'][idx_tr], y[idx_tr], comps)
            f2 = csp_filters(sig['beta'][idx_tr], y[idx_tr], comps)
            a = np.concatenate([csp_feat(sig['mu'][idx_tr], f1), csp_feat(sig['beta'][idx_tr], f2)], axis=1)
            b = np.concatenate([csp_feat(sig['mu'][idx_te], f1), csp_feat(sig['beta'][idx_te], f2)], axis=1)
            return a, b
        raise ValueError(name)

    def loso(name, comps, C):
        prob = np.zeros((int(tr_mask.sum()), 4))
        subj_tr = subj[tr_mask]
        for s in TRAIN:
            m_out = subj_tr == s
            a, b = feats(name, comps, idx_tr_all[~m_out], idx_tr_all[m_out])
            model = svm(C).fit(a, y[tr_mask][~m_out])
            prob[m_out] = model.predict_proba(b)
        ba = float(balanced_accuracy_score(y[tr_mask], prob.argmax(axis=1)))
        return ba, prob

    res = {'scope': 'train A01-A05 LOSO; val reported; test A08-A09 NOT loaded',
           'results': {}, 'bootstrap': {}, 'val': {}, 'elapsed_s': None}

    # 1) 固定配置复核 + bootstrap
    fixed_ba, fixed_prob = loso('csp', 4, 2.0)
    res['results']['csp_wide4_svm_C2 (fixed, v1.4)'] = fixed_ba
    ytr = y[tr_mask]
    boots = []
    for _ in range(2000):
        idx = RNG.randint(0, len(ytr), len(ytr))
        boots.append(balanced_accuracy_score(ytr[idx], fixed_prob[idx].argmax(axis=1)))
    res['bootstrap']['fixed_config'] = {
        'ba': fixed_ba, 'ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
        'kappa': float(cohen_kappa_score(ytr, fixed_prob.argmax(axis=1)))}

    # 2) 收口候选
    for name, comps, C in [('csp_tan', 4, 2.0), ('csp_tan', 4, 5.0), ('csp_tan', 6, 2.0),
                           ('csp_mu_beta', 4, 2.0), ('csp', 6, 2.0), ('csp', 2, 2.0),
                           ('csp', 4, 5.0)]:
        ba, _ = loso(name, comps, C)
        res['results'][f'{name}_{comps}_svm_C{C:g}'] = ba
        print(f'{name} comps={comps} C={C}: LOSO {ba:.4f}', flush=True)

    best_name, best_ba = max(res['results'].items(), key=lambda kv: kv[1])
    res['best'] = {'config': best_name, 'loso_ba': best_ba,
                   'baseline_r16': 0.3800, 'improved': bool(best_ba > 0.3800 + 1e-9)}
    # val：v1.4 的固定配置（CSP wide/+4/SVM C2）报一次
    a, b = feats('csp', 4, idx_tr_all, np.where(va_mask)[0])
    model = svm(2.0).fit(a, y[tr_mask])
    pv = model.predict_proba(b)
    res['val']['csp_wide4_svm_C2'] = {
        'ba': float(balanced_accuracy_score(y[va_mask], pv.argmax(axis=1))),
        'kappa': float(cohen_kappa_score(y[va_mask], pv.argmax(axis=1)))}
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'bcic_final_dev.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
