#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_kernel_dev.py — BCIC-IV-2a 同协议（CSBrain/CBraMod）**dev-only** 第三轮。

基线（R7）：切空间 + RBF-SVM 零样本 LOSO **.3542**；EA + CSP + 切空间 .4777（transductive）。
本轮候选（全部 train 折内拟合；EA 变体单列）：
  1. `tan_tn`：逐 trial 协方差做迹归一（scale-invariant，非 transductive）→ 切空间 + SVM；
  2. `multiband_svm`：mu/beta/wide 三频带切空间各自 SVM → 概率平均；
  3. `multiband_mix`：SVM + logreg 概率平均（三频带 × 两模型）；
  4. `csp_mu_svm` / `csp_wide_svm`：CSP logvar + SVM；
  5. `EA_*`：同样设置但先逐 session 白化（**transductive，单列**）。

只用 A01–A05（LOSO）与 A06–A07（val，只报）；**test A08–A09 不加载**。

用法：uv run --extra science python tools/bcic2a_kernel_dev.py --out runs/<rid>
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
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bcic2a_csbrain_protocol import TRAIN, VAL, TEST, load, preprocess  # noqa: E402

BANDS = {'delta': (1, 4), 'theta': (4, 8), 'mu': (8, 13), 'beta': (13, 30), 'wide': (8, 30)}


def clf(kind):
    if kind == 'svm':
        return make_pipeline(StandardScaler(), SVC(kernel='rbf', C=2.0, gamma='scale',
                                                   class_weight='balanced', probability=True,
                                                   random_state=20261113))
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))


def band(X, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], btype='bandpass', fs=200.0, output='sos'), X, axis=-1)


def tangent(covs, trace_norm=False):
    n, ch, _ = covs.shape
    iu = np.triu_indices(ch)
    w = np.full(len(iu[0]), np.sqrt(2.0)); w[iu[0] == iu[1]] = 1.0
    out = np.empty((n, len(iu[0])))
    for i in range(n):
        c = covs[i]
        if trace_norm:
            c = c / max(np.trace(c), 1e-20) * ch
        ev, evec = np.linalg.eigh(c)
        out[i] = ((evec * np.log(np.maximum(ev, 1e-12))) @ evec.T)[iu] * w
    return out


def block_cov(x):
    n, ch, t = x.shape
    z = x - x.mean(axis=-1, keepdims=True)
    covs = np.einsum('nct,ndt->ncd', z, z) / (t - 1)
    reg = 1e-6 * np.maximum(np.trace(covs, axis1=1, axis2=2) / ch, 1e-20)
    return covs + reg[:, None, None] * np.eye(ch)[None]


def csp_filters(X, y, comps=3):
    z = X - X.mean(axis=-1, keepdims=True)
    out = []
    for c in range(4):
        cls, oth = np.where(y == c)[0], np.where(y != c)[0]
        Cc = np.einsum('nct,ndt->cd', z[cls], z[cls]) / (z.shape[2] - 1) / len(cls)
        Co = np.einsum('nct,ndt->cd', z[oth], z[oth]) / (z.shape[2] - 1) / len(oth)
        ev, V = sp_eigh(Cc, Cc + Co)
        order = np.argsort(ev)[::-1]
        k = comps // 2
        out.append(V[:, order[:k]]); out.append(V[:, order[-k:]])
    return out


def csp_feat(X, filters):
    cols = []
    for W in filters:
        p = np.einsum('ck,nct->nkt', W, X)
        cols.append(np.log(np.maximum(p.var(axis=-1), 1e-12)))
    return np.concatenate(cols, axis=1)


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
        W = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-9))) @ V.T
        out[idx] = np.einsum('ck,nkt->nct', W, X[idx])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X, y, subj, sess, _ = load()
    assert not set(subj.tolist()) & set(TEST)
    Xp = preprocess(X)
    groups = np.array([f'{s}|{ss}' for s, ss in zip(subj, sess)])
    tr_mask = np.isin(subj, TRAIN)
    va_mask = np.isin(subj, VAL)

    def build(Xsig):
        F = {}
        for name, (lo, hi) in BANDS.items():
            b = band(Xsig, lo, hi)
            covs = block_cov(b)
            F[f'tan_{name}'] = tangent(covs)
            F[f'tan_tn_{name}'] = tangent(covs, trace_norm=True)
        # CSP（在训练折内拟合，这里只存信号，特征在折内算）
        return F, {k: band(Xsig, *v) for k, v in BANDS.items()}

    F, Xbands = build(Xp)
    F_ea, Xbands_ea = build(ea_whiten(Xp, groups))

    res = {'scope': 'train A01-A05 LOSO; val A06-A07 reported; test A08-A09 NOT loaded',
           'results': {}}

    def evaluate(make_prob, name, transductive=False):
        """LOSO 只算 train 侧；val 用**全 train 拟合一次**再报（不参与选择）。"""
        prob = np.zeros((len(y), 4))
        src = F_ea if transductive else F
        bands = Xbands_ea if transductive else Xbands
        for s in TRAIN:
            te = (subj == s) & tr_mask
            tr = tr_mask & ~(subj == s)
            p_te, _ = make_prob(np.where(tr)[0], np.where(te)[0], src, bands,
                                np.where(tr_mask)[0], np.where(va_mask)[0])
            prob[te] = p_te
        ba = float(balanced_accuracy_score(y[tr_mask], prob[tr_mask].argmax(axis=1)))
        tr_all = np.where(tr_mask)[0]
        va_all = np.where(va_mask)[0]
        _, p_va = make_prob(tr_all, tr_all[:1], src, bands, tr_all, va_all)
        vba = float(balanced_accuracy_score(y[va_mask], p_va.argmax(axis=1)))
        res['results'][name] = {'loso_ba': ba, 'val_ba': vba, 'transductive': transductive}
        print(f'{name}: LOSO {ba:.4f} | val {vba:.4f}', flush=True)

    def single(key, kind):
        def f(tr, te, Fs, bands, tr_all, va_all):
            m = clf(kind).fit(Fs[key][tr], y[tr])
            return m.predict_proba(Fs[key][te]), m.predict_proba(Fs[key][va_all])
        return f

    def multiband(keys, kinds):
        def f(tr, te, Fs, bands, tr_all, va_all):
            p_te = np.zeros((len(te), 4)); p_va = np.zeros((len(va_all), 4))
            for k, kind in zip(keys, kinds):
                m = clf(kind).fit(Fs[k][tr], y[tr])
                p_te += m.predict_proba(Fs[k][te]); p_va += m.predict_proba(Fs[k][va_all])
            return p_te / len(keys), p_va / len(keys)
        return f

    def csp_band(band_key, kind):
        def f(tr, te, Fs, bands, tr_all, va_all):
            filt = csp_filters(bands[band_key][tr], y[tr], comps=4)
            Xtr = csp_feat(bands[band_key][tr], filt)
            Xte = csp_feat(bands[band_key][te], filt)
            Xva = csp_feat(bands[band_key][va_all], filt)
            m = clf(kind).fit(Xtr, y[tr])
            return m.predict_proba(Xte), m.predict_proba(Xva)
        return f

    cands = [
        ('tan_mu_svm', single('tan_mu', 'svm'), False),
        ('tan_tn_wide_svm', single('tan_tn_wide', 'svm'), False),
        ('tan_tn_mu_svm', single('tan_tn_mu', 'svm'), False),
        ('multiband_svm', multiband(['tan_mu', 'tan_beta', 'tan_wide'], ['svm'] * 3), False),
        ('multiband_mix', multiband(['tan_mu', 'tan_beta', 'tan_wide'],
                                    ['svm', 'svm', 'lda']), False),
        ('csp_mu_svm', csp_band('mu', 'svm'), False),
        ('csp_wide_svm', csp_band('wide', 'svm'), False),
        ('EA_tan_wide_svm', single('tan_wide', 'svm'), True),
        ('EA_multiband_svm', multiband(['tan_mu', 'tan_beta', 'tan_wide'], ['svm'] * 3), True),
        ('EA_multiband_mix', multiband(['tan_mu', 'tan_beta', 'tan_wide'],
                                       ['svm', 'svm', 'lda']), True),
    ]
    for name, fn, trans in cands:
        evaluate(fn, name, transductive=trans)

    best = max(((k, v) for k, v in res['results'].items() if not v['transductive']),
               key=lambda kv: kv[1]['loso_ba'])
    res['best_non_transductive'] = {'config': best[0], **best[1]}
    best_any = max(res['results'].items(), key=lambda kv: kv[1]['loso_ba'])
    res['best_any'] = {'config': best_any[0], **best_any[1]}
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'bcic_kernel_dev.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'best_non_transductive': res['best_non_transductive'],
                      'best_any': res['best_any'], 'elapsed': res['elapsed_s']},
                     indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
