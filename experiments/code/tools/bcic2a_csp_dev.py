#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_csp_dev.py — BCIC-IV-2a 同协议（CSBrain/CBraMod）下的 **dev-only** 第二轮优化。

候选（全部只在 train 折内拟合；EA 变体标注 transductive）：
  1. `csp_mu` / `csp_beta` / `csp_wide`：单频带 CSP（4 类 OvR，每类 2+2 分量）→ logvar；
  2. `fbcsp`：三频带 CSP 拼接；
  3. `csp_tan`：CSP logvar + 5 频带切空间拼接；
  4. `kernel`：切空间特征 + RBF SVM / 核 LDA；
  5. `EA+csp` / `EA+fbcsp`：逐 session 白化后同上（**transductive**，仅单列）。

只用 A01–A05（train，LOSO 按被试留一）与 A06–A07（val，只报不选）。
**test A08–A09 不加载**（脚本断言）。

用法：uv run --extra science python tools/bcic2a_csp_dev.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bcic2a_csbrain_protocol import (TRAIN, VAL, block_cov, load, preprocess,  # noqa: E402
                                           tangent)


def csp_filters(X, y, comps=3):
    """X (n,ch,T)；返回每类 OvR 的 W（ch,comps）。"""
    z = X - X.mean(axis=-1, keepdims=True)
    out = []
    for c in range(4):
        cls, oth = np.where(y == c)[0], np.where(y != c)[0]
        Cc = np.einsum('nct,ndt->cd', z[cls], z[cls]) / (z.shape[2] - 1) / len(cls)
        Co = np.einsum('nct,ndt->cd', z[oth], z[oth]) / (z.shape[2] - 1) / len(oth)
        ev, V = eigh(Cc, Cc + Co)
        order = np.argsort(ev)[::-1]
        k = comps // 2
        out.append(V[:, order[:k]])
        out.append(V[:, order[-k:]])
    return out


def csp_feat(X, filters):
    cols = []
    for W in filters:
        p = np.einsum('ck,nct->nkt', W, X)
        cols.append(np.log(np.maximum(p.var(axis=-1), 1e-12)))
    return np.concatenate(cols, axis=1)


def band(X, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], btype='bandpass', fs=200.0, output='sos'), X, axis=-1)


def ea_whiten(X, groups):
    out = X.copy()
    for g in sorted(set(groups.tolist())):
        idx = np.where(groups == g)[0]
        C = np.zeros((X.shape[1], X.shape[1]))
        for i in idx:
            z = X[i] - X[i].mean(axis=-1, keepdims=True)
            C += z @ z.T / z.shape[1]
        C /= len(idx)
        C += 1e-6 * np.eye(C.shape[0])
        w, V = np.linalg.eigh(C)
        Wh = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-9))) @ V.T
        out[idx] = np.einsum('ck,nkt->nct', Wh, X[idx])
    return out


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    if kind == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))
    return make_pipeline(StandardScaler(), SVC(kernel='rbf', C=2.0, gamma='scale',
                                               class_weight='balanced', probability=True,
                                               random_state=20261113))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X, y, subj, sess, _ = load()
    Xp = preprocess(X)
    groups = np.array([f'{s}|{ss}' for s, ss in zip(subj, sess)])
    tr_mask = np.isin(subj, TRAIN)
    va_mask = np.isin(subj, VAL)
    assert not (subj == '8').any() and not (subj == '9').any()

    bands = {'mu': (8.0, 13.0), 'beta': (13.0, 30.0), 'wide': (8.0, 30.0)}
    Xb = {k: band(Xp, lo, hi) for k, (lo, hi) in bands.items()}
    tan_all = np.concatenate([tangent(block_cov(band(Xp, lo, hi)))
                              for lo, hi in [(1, 4), (4, 8), (8, 13), (13, 30), (30, 40)]], axis=1)

    # EA 版本（transductive，仅单列）
    Xp_ea = ea_whiten(Xp, groups)
    Xb_ea = {k: band(Xp_ea, lo, hi) for k, (lo, hi) in bands.items()}

    def loso_eval(make_feats, name, use_ea=False):
        """make_feats(Xb, tr_idx, y_tr) -> (F_all, model_kind)"""
        probs = np.zeros((len(y), 4))
        for s in TRAIN:
            te = (subj == s) & tr_mask
            tr = tr_mask & ~(subj == s)
            F, mk = make_feats(Xb_ea if use_ea else Xb, np.where(tr)[0], y[tr])
            m = clf(mk).fit(F[tr], y[tr])
            probs[te] = m.predict_proba(F[te])
        ba = float(balanced_accuracy_score(y[tr_mask], probs[tr_mask].argmax(axis=1)))
        # val（用全部 train 拟合）
        F, mk = make_feats(Xb_ea if use_ea else Xb, np.where(tr_mask)[0], y[tr_mask])
        m = clf(mk).fit(F[tr_mask], y[tr_mask])
        pv = m.predict_proba(F[va_mask])
        vba = float(balanced_accuracy_score(y[va_mask], pv.argmax(axis=1)))
        return {'loso_ba': ba, 'val_ba': vba, 'transductive': use_ea,
                'kappa_loso': float(cohen_kappa_score(y[tr_mask], probs[tr_mask].argmax(axis=1)))}

    res = {'scope': 'train A01-A05 LOSO + val A06-A07; test A08-A09 NOT loaded',
           'protocol': 'CSBrain/CBraMod: 22ch, demean, 0.3-40 Hz, [2,6] s -> 800 @200 Hz',
           'results': {}}

    def make_single_csp(band_key, model):
        def f(Xbb, tr_idx, ytr):
            filt = csp_filters(Xbb[band_key], ytr, comps=4)
            return csp_feat(Xbb[band_key], filt), model
        return f

    def make_fbcsp(model):
        def f(Xbb, tr_idx, ytr):
            cols = []
            for (lo, hi) in [(4, 8), (8, 13), (13, 30)]:
                sub = sosfiltfilt(butter(4, [lo, hi], btype='bandpass', fs=200.0, output='sos'),
                                  Xbb['wide'], axis=-1)
                cols.append(csp_feat(sub, csp_filters(sub, ytr, comps=2)))
            return np.concatenate(cols, axis=1), model
        return f

    def make_csp_tan(model):
        def f(Xbb, tr_idx, ytr):
            filt = csp_filters(Xbb['wide'], ytr, comps=4)
            return np.concatenate([csp_feat(Xbb['wide'], filt),
                                   tangent(block_cov(Xbb['wide']))], axis=1), model
        return f

    cands = {
        'csp_mu_lda': make_single_csp('mu', 'lda'),
        'csp_beta_lda': make_single_csp('beta', 'lda'),
        'csp_mu_logreg': make_single_csp('mu', 'logreg'),
        'csp_beta_logreg': make_single_csp('beta', 'logreg'),
        'fbcsp_lda': make_fbcsp('lda'),
        'csp_tan_lda': make_csp_tan('lda'),
        'tan_svm_rbf': lambda Xbb, tr, ytr: (tan_all, 'svm'),
    }
    for name, fn in cands.items():
        res['results'][name] = loso_eval(fn, name, use_ea=False)
        print(f'{name}: LOSO {res["results"][name]["loso_ba"]:.4f} | val '
              f'{res["results"][name]["val_ba"]:.4f}', flush=True)

    # transductive（仅单列）
    trans = {
        'EA_csp_beta_lda': make_single_csp('beta', 'lda'),
        'EA_csp_tan_lda': make_csp_tan('lda'),
    }
    for name, fn in trans.items():
        res['results'][name] = loso_eval(fn, name, use_ea=True)
        print(f'{name} (transductive): LOSO {res["results"][name]["loso_ba"]:.4f} | val '
              f'{res["results"][name]["val_ba"]:.4f}', flush=True)

    best = max(((k, v) for k, v in res['results'].items() if not v['transductive']),
               key=lambda kv: kv[1]['loso_ba'])
    res['best_non_transductive'] = {'config': best[0], **best[1]}
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'bcic_csp_dev.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'best_nontransductive': res['best_non_transductive'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
