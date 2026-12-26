#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_protocol_diag.py — 诊断：为什么同协议（无 EA）跨被试 LOSO 只有 ~.33。

三个口径（都只用 train+val 被试，不读 test A08–A09）：
  1. **within-subject / cross-session**：A0x 的 0train 训练 → 1test 测试（4 类），看管线是否能学；
  2. **cross-subject 无 EA**：A01–A05 内 LOSO（与主脚本一致，作为基线）；
  3. **cross-subject + EA（transductive，仅诊断）**：逐 session 白化后再 LOSO。

用法：uv run --extra science python tools/bcic2a_protocol_diag.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bcic2a_csbrain_protocol import (TRAIN, VAL, load, preprocess, features)  # noqa: E402


def clf(kind='lda'):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))
    return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))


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


def bp_rel(X, f, pxx):
    pass


def tangent_train_ref(X, Xtr_idx):
    """用 train 参考矩阵重中心（只用 train 统计，非 transductive）。"""
    from tools.bcic2a_csbrain_protocol import block_cov, tangent
    covs = block_cov(X)
    Cref = covs[Xtr_idx].mean(axis=0)
    Cref += 1e-6 * np.eye(Cref.shape[0])
    w, V = np.linalg.eigh(Cref)
    W = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-9))) @ V.T
    return tangent(np.einsum('ck,nkl,dl->ncd', W, covs, W))


def csp_transform(X, y, comps=4):
    from scipy.linalg import eigh
    out = []
    for c in range(4):
        cls = np.where(y == c)[0]
        oth = np.where(y != c)[0]
        def cov(idx):
            z = X[idx] - X[idx].mean(axis=-1, keepdims=True)
            return np.einsum('nct,ndt->cd', z, z) / (z.shape[2] - 1) / len(idx)
        Cc, Co = cov(cls), cov(oth)
        ev, V = eigh(Cc, Cc + Co)
        W = V[:, np.argsort(ev)[::-1][:comps]]
        proj = np.einsum('ck,nkt->nct', W, X)
        out.append(np.log(np.maximum(proj.var(axis=-1), 1e-12)))
    return np.concatenate(out, axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    X, y, subj, sess, run = load()          # train+val only, 96 trials dropped
    Xp = preprocess(X)
    groups = np.array([f'{s}|{ss}' for s, ss in zip(subj, sess)])
    F = features(Xp)
    F_ea = features(ea_whiten(Xp, groups))
    res = {'scope': 'train A01-A05 + val A06-A07; test A08-A09 NOT loaded',
           'within_subject_cross_session': {}, 'cross_subject_noEA': {}, 'cross_subject_EA': {}}

    # 1) within-subject：0train → 1test
    for fname in ('bp110', 'tan5'):
        for mname in ('lda', 'logreg'):
            bas = []
            for s in TRAIN:
                tr = (subj == s) & (sess == '0train')
                te = (subj == s) & (sess == '1test')
                m = clf(mname).fit(F[fname][tr], y[tr])
                bas.append(balanced_accuracy_score(y[te], m.predict(F[fname][te])))
            res['within_subject_cross_session'][f'{fname}_{mname}'] = {
                'mean_ba': float(np.mean(bas)), 'per_subject': [float(b) for b in bas]}

    # 2) cross-subject 无 EA（A01–A05 LOSO）
    for fname in ('bp110', 'tan5', 'bp_tan'):
        for mname in ('lda', 'logreg'):
            probs = np.zeros((len(y), 4))
            tr_mask = np.isin(subj, TRAIN)
            for s in TRAIN:
                te = (subj == s) & tr_mask
                tr = tr_mask & ~(subj == s)
                m = clf(mname).fit(F[fname][tr], y[tr])
                probs[te] = m.predict_proba(F[fname][te])
            res['cross_subject_noEA'][f'{fname}_{mname}'] = float(balanced_accuracy_score(
                y[tr_mask], probs[tr_mask].argmax(axis=1)))

    # 3) cross-subject + EA（transductive，仅诊断）
    for fname in ('bp110', 'tan5', 'bp_tan'):
        for mname in ('lda', 'logreg'):
            probs = np.zeros((len(y), 4))
            tr_mask = np.isin(subj, TRAIN)
            for s in TRAIN:
                te = (subj == s) & tr_mask
                tr = tr_mask & ~(subj == s)
                m = clf(mname).fit(F_ea[fname][tr], y[tr])
                probs[te] = m.predict_proba(F_ea[fname][te])
            res['cross_subject_EA'][f'{fname}_{mname}'] = float(balanced_accuracy_score(
                y[tr_mask], probs[tr_mask].argmax(axis=1)))

    # 4) 非 transductive 的 dev 改进尝试（全部只用 train 侧统计拟合）
    from scipy.signal import butter, sosfiltfilt, welch
    from tools.bcic2a_csbrain_protocol import BANDS as _B
    from tools.bcic2a_csbrain_protocol import block_cov, tangent
    f_, pxx = welch(Xp, fs=200.0, nperseg=200, noverlap=100, axis=-1)
    bp = np.empty((Xp.shape[0], len(_B), Xp.shape[1]))
    for b, (_, lo, hi) in enumerate(_B):
        m = (f_ >= lo) & (f_ < hi)
        bp[:, b, :] = pxx[:, :, m].sum(axis=-1)
    tot = bp.sum(axis=1, keepdims=True)
    rel = (bp / np.maximum(tot, 1e-20)).transpose(0, 2, 1).reshape(Xp.shape[0], -1)
    rel = np.log10(np.maximum(rel, 1e-20))
    F['bp110_rel'] = rel
    tr_mask = np.isin(subj, TRAIN)
    # tan_ref：每个 train 折内拟合参考
    tan_ref = np.zeros((len(y), 253 * len(_B)))
    for s in TRAIN:
        te = (subj == s) & tr_mask
        tr = tr_mask & ~(subj == s)
        for bi, (_, lo, hi) in enumerate(_B):
            sos = butter(4, [lo, hi], btype='bandpass', fs=200.0, output='sos')
            fw = sosfiltfilt(sos, Xp, axis=-1)
            tan_ref[te, bi*253:(bi+1)*253] = tangent_train_ref(fw, np.where(tr)[0])[te]
    F['tan_ref'] = tan_ref
    res['improved_noEA'] = {}
    for fname in ('bp110_rel', 'tan_ref'):
        for mname in ('lda', 'logreg'):
            probs = np.zeros((len(y), 4))
            for s in TRAIN:
                te = (subj == s) & tr_mask
                tr = tr_mask & ~(subj == s)
                m = clf(mname).fit(F[fname][tr], y[tr])
                probs[te] = m.predict_proba(F[fname][te])
            res['improved_noEA'][f'{fname}_{mname}'] = float(balanced_accuracy_score(
                y[tr_mask], probs[tr_mask].argmax(axis=1)))
    (out / 'diag.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
