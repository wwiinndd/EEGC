#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_csp_sweep.py — BCIC-IV-2a 同协议 **dev-only** 第四轮：CSP 网格 + **嵌套选型**。

背景：R16 的 CSP(8–30)+SVM 到 LOSO .3800（单配置、无调参）。
本轮把「CSP 频带 × 分量数 × 分类器」做成网格，并用**嵌套交叉验证**避免选型乐观：
  外层 = A01–A05 留一被试；内层 = 外层训练集内再做留一被试选配置；
  报告的是**嵌套 OOF**（诚实），另报「全 train 选出配置」的 val 数字。
候选网格：band ∈ {mu, beta, wide} × comps ∈ {2,4,6} × model ∈ {svm, lda}，另加 CSP+tan 拼接。

test A08–A09 不加载。

用法：uv run --extra science python tools/bcic2a_csp_sweep.py --out runs/<rid>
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bcic2a_csbrain_protocol import TRAIN, VAL, TEST, block_cov, load, preprocess, tangent  # noqa: E402

BANDS = {'mu': (8, 13), 'beta': (13, 30), 'wide': (8, 30)}
GRID = [(b, c, m) for b in BANDS for c in (2, 4, 6) for m in ('svm', 'lda')]
GRID += [('wide_tan', c, m) for c in (4, 6) for m in ('svm', 'lda')]


def clf(kind):
    if kind == 'svm':
        return make_pipeline(StandardScaler(), SVC(kernel='rbf', C=2.0, gamma='scale',
                                                   class_weight='balanced', probability=True,
                                                   random_state=20261113))
    return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))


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


def make_X(sig, band_name, comps, y_tr, idx_tr, idx_te):
    if band_name == 'wide_tan':
        sub = sig['wide']
        filt = csp_filters(sub[idx_tr], y_tr, comps)
        Ftr = np.concatenate([csp_feat(sub[idx_tr], filt), tangent(block_cov(sub[idx_tr]))], axis=1)
        Fte = np.concatenate([csp_feat(sub[idx_te], filt), tangent(block_cov(sub[idx_te]))], axis=1)
        return Ftr, Fte
    sub = sig[band_name]
    filt = csp_filters(sub[idx_tr], y_tr, comps)
    return csp_feat(sub[idx_tr], filt), csp_feat(sub[idx_te], filt)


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
    sig['wide_tan'] = sig['wide']
    tr_mask = np.isin(subj, TRAIN)
    va_mask = np.isin(subj, VAL)

    def fit_predict(cfg, idx_tr, idx_te):
        b, comps, m = cfg
        Ftr, Fte = make_X(sig, b, comps, y[idx_tr], idx_tr, idx_te)
        model = clf(m).fit(Ftr, y[idx_tr])
        return model.predict_proba(Fte)

    def inner_select(idx_tr, subj_tr):
        """在外层训练集内留一被试选配置（内层 honest）。"""
        best, best_ba = None, -1
        for cfg in GRID:
            pred = np.zeros((len(idx_tr), 4))
            for s in sorted(set(subj_tr.tolist())):
                m_in = np.array([sj == s for sj in subj_tr])
                p = fit_predict(cfg, idx_tr[~m_in], idx_tr[m_in])
                pred[m_in] = p
            ba = balanced_accuracy_score(y[idx_tr], pred.argmax(axis=1))
            if ba > best_ba:
                best, best_ba = cfg, ba
        return best, best_ba

    res = {'scope': 'train A01-A05 nested LOSO; val A06-A07 reported; test A08-A09 NOT loaded',
           'grid_size': len(GRID), 'outer': {}, 'nested_oof': {}, 'val': {}}

    # ---------- 嵌套 LOSO ----------
    nested_pred = np.zeros((int(tr_mask.sum()), 4))
    chosen = {}
    idx_all = np.where(tr_mask)[0]
    subj_all = subj[tr_mask]
    for s in TRAIN:
        m_out = subj_all == s
        idx_tr, idx_te = idx_all[~m_out], idx_all[m_out]
        cfg, inner_ba = inner_select(idx_tr, subj[idx_tr])
        chosen[str(s)] = {'config': list(cfg), 'inner_ba': inner_ba}
        nested_pred[m_out] = fit_predict(cfg, idx_tr, idx_te)
        print(f'outer {s}: cfg {cfg} inner {inner_ba:.4f}', flush=True)
    res['nested_oof'] = {
        'ba': float(balanced_accuracy_score(y[tr_mask], nested_pred.argmax(axis=1))),
        'kappa': float(cohen_kappa_score(y[tr_mask], nested_pred.argmax(axis=1))),
        'chosen_per_fold': chosen}

    # ---------- 参考：用全 train LOSO 选出的单一配置（会略乐观）----------
    scores = []
    for cfg in GRID:
        pred = np.zeros((int(tr_mask.sum()), 4))
        for s in TRAIN:
            m_out = subj_all == s
            pred[m_out] = fit_predict(cfg, idx_all[~m_out], idx_all[m_out])
        ba = balanced_accuracy_score(y[tr_mask], pred.argmax(axis=1))
        scores.append((cfg, float(ba)))
    best_cfg, best_ba = max(scores, key=lambda kv: kv[1])
    res['single_config_loso'] = {'config': list(best_cfg), 'ba': best_ba,
                                 'note': 'selected on the same OOF → 乐观，仅作参考；嵌套数字见 nested_oof'}
    # val：用 best_cfg 在全部 train 上拟合并报
    pv = fit_predict(best_cfg, idx_all, np.where(va_mask)[0])
    res['val'] = {'config': list(best_cfg),
                  'recording_ba': float(balanced_accuracy_score(y[va_mask], pv.argmax(axis=1))),
                  'kappa': float(cohen_kappa_score(y[va_mask], pv.argmax(axis=1)))}

    res['grid_scores'] = [{'config': list(c), 'ba': b} for c, b in sorted(scores, key=lambda kv: -kv[1])]
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'bcic_csp_sweep.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'nested_oof_ba': res['nested_oof']['ba'],
                      'best_single': res['single_config_loso'],
                      'val': res['val'], 'elapsed': res['elapsed_s']},
                     indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
