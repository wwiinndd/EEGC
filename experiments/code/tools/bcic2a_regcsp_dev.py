#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_regcsp_dev.py — BCIC-IV-2a 部署协议上的**训练侧正则化 CSP**（非 DL，dev-only）。

背景（见 notes/bcic2a-theory-diag-2026-11-14.md）：
  - 部署协议 CSP(8–30)+SVM 零样本 dev **.3800 / val .3160**；
  - 诊断：跨被试同类位移是类间位移的 4.78 倍（功率）/1.55 倍（协方差 AIRM）；
    CSP 滤波器跨被试 cos .481（随机 .360±.060），同被试跨 session 也只 .602
    → 既有**被试位移**，也有**小样本协方差估计噪声**。
本轮只做**训练侧**（不用目标域无标签数据）的经典修法：
  1. `csp_std_*`：标准 OvR CSP（2+2 comps/类）+ LDA / RBF-SVM —— 内部基线；
  2. `csp_lw_*`：每类协方差用 **Ledoit-Wolf 收缩**（sklearn 实现，自动选收缩系数）；
  3. `rcsp_a{...}`：**RCSP**（复合协方差正则，(1−α)C + α·tr(C)/ch·I，固定 α，不选优）；
  4. `fbcsp`：4–8 / 8–13 / 13–30 三子带各做 CSP 后拼接 + LDA（FBCSP 式，无 MI 特征选择）。
另列 transductive 对照（EA 白化后同样配置，**单列**，不算零样本）：
  5. `*_ea`。

口径（跑之前写死）：
  - 协议：CSBrain/CBraMod（A01–05 train / A06–07 val，[2,6] s→800 @200 Hz，删 A04T 96）；test A08–09 **不加载**；
  - 评估：train 内 leave-one-subject-out（5 折）pooled BA；val 用全 train 拟合后只报不选；
  - 固定配置、不做任何网格挑选；α 与收缩方式都按**预先列出的**配置各报一次（不是选出来的）；
  - 指标 BA 主 + 逐被试 BA + Kappa/wF1。

用法：`.venv/bin/python tools/bcic2a_regcsp_dev.py --out runs/<rid>/regcsp.json`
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
from sklearn.covariance import ledoit_wolf
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.bcic2a_csbrain_protocol import load, preprocess, TRAIN, VAL, TEST  # noqa: E402

FS = 200.0
FB = [(4.0, 8.0), (8.0, 13.0), (13.0, 30.0)]
WIDE = (8.0, 30.0)


def band(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    sos = butter(4, [lo, hi], btype='bandpass', fs=FS, output='sos')
    return sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def trial_cov(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    z = x[idx] - x[idx].mean(axis=-1, keepdims=True)
    return np.einsum('nct,ndt->cd', z, z) / (z.shape[-1] - 1) / len(idx)


def shrink_to_identity(C: np.ndarray, alpha: float) -> np.ndarray:
    ch = C.shape[0]
    return (1 - alpha) * C + alpha * np.trace(C) / ch * np.eye(ch)


def csp_filters(Xband: np.ndarray, y: np.ndarray, comps: int = 2, mode: str = 'std',
                alpha: float = 0.1) -> list[np.ndarray]:
    """4 类 OvR CSP；mode ∈ {std, lw, rcsp}。返回每个类的 k+k 个滤波器。"""
    z = Xband - Xband.mean(axis=-1, keepdims=True)
    out = []
    k = comps
    for c in range(4):
        cls, oth = np.where(y == c)[0], np.where(y != c)[0]
        if mode == 'lw':
            ch = z.shape[1]
            # Ledoit-Wolf：把 (n_trial, ch, T) 摊平成 (n_trial*T, ch) 的样本矩阵
            Cc = ledoit_wolf(z[cls].transpose(0, 2, 1).reshape(-1, ch))[0]
            Co = ledoit_wolf(z[oth].transpose(0, 2, 1).reshape(-1, ch))[0]
        else:
            Cc, Co = trial_cov(z, cls), trial_cov(z, oth)
            if mode == 'rcsp':
                Cc, Co = shrink_to_identity(Cc, alpha), shrink_to_identity(Co, alpha)
        Cc = Cc + 1e-6 * np.eye(Cc.shape[0])
        Co = Co + 1e-6 * np.eye(Co.shape[0])
        ev, V = eigh(Cc, Cc + Co)
        order = np.argsort(ev)[::-1]
        out.append(V[:, order[:k]])
        out.append(V[:, order[-k:]])
    return out


def csp_feat(Xband: np.ndarray, filters: list[np.ndarray]) -> np.ndarray:
    cols = []
    for W in filters:
        p = np.einsum('ck,nct->nkt', W, Xband)
        cols.append(np.log(np.maximum(p.var(axis=-1), 1e-12)))
    return np.concatenate(cols, axis=1)


def clf(kind: str):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(),
                         SVC(kernel='rbf', C=2.0, gamma='scale', class_weight='balanced',
                             probability=True, random_state=0))


def met(y, p):
    return {'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted'))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    X, y, subj, sess, _ = load()
    assert not set(subj.tolist()) & set(TEST), 'test 漏进来'
    Xp = preprocess(X)
    print(f'loaded {X.shape} -> {Xp.shape}; subjects {sorted(set(subj.tolist()))}', flush=True)
    groups = np.array([f'{s}|{ss}' for s, ss in zip(subj, sess)])

    def ea_whiten(sig: np.ndarray) -> np.ndarray:
        out = sig.copy()
        for g in sorted(set(groups.tolist())):
            idx = np.where(groups == g)[0]
            C = np.zeros((sig.shape[1], sig.shape[1]))
            for i in idx:
                z = sig[i] - sig[i].mean(axis=-1, keepdims=True)
                C += z @ z.T / z.shape[-1]
            C /= len(idx)
            C += 1e-6 * np.eye(C.shape[0])
            w, V = np.linalg.eigh(C)
            Wm = V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-9))) @ V.T
            out[idx] = np.einsum('ck,nkt->nct', Wm, sig[idx])
        return out

    Xea = ea_whiten(Xp)
    bands = {'wide': band(Xp, *WIDE), 'fb': [band(Xp, *b) for b in FB],
             'wide_ea': band(Xea, *WIDE), 'fb_ea': [band(Xea, *b) for b in FB]}
    tr_mask = np.isin(subj, TRAIN)
    va_mask = np.isin(subj, VAL)

    configs = [
        ('csp_std_lda', 'wide', 'std', 0.0, 'lda', False),
        ('csp_std_svm', 'wide', 'std', 0.0, 'svm', False),
        ('csp_lw_lda', 'wide', 'lw', 0.0, 'lda', False),
        ('csp_lw_svm', 'wide', 'lw', 0.0, 'svm', False),
        ('rcsp_a0.05_lda', 'wide', 'rcsp', 0.05, 'lda', False),
        ('rcsp_a0.10_lda', 'wide', 'rcsp', 0.10, 'lda', False),
        ('rcsp_a0.30_lda', 'wide', 'rcsp', 0.30, 'lda', False),
        ('rcsp_a0.10_svm', 'wide', 'rcsp', 0.10, 'svm', False),
        ('fbcsp_lda', 'fb', 'std', 0.0, 'lda', False),
        ('fbcsp_lw_lda', 'fb', 'lw', 0.0, 'lda', False),
        ('csp_lw_lda_ea', 'wide_ea', 'lw', 0.0, 'lda', True),
        ('fbcsp_lda_ea', 'fb_ea', 'std', 0.0, 'lda', True),
    ]

    def make_feats(band_key, mode, alpha, offset, te, va):
        """在 offset 行上拟合 CSP，返回 (offset 特征, te 特征, va 特征)。"""
        if band_key in ('wide', 'wide_ea'):
            sig = bands[band_key]
            filt = csp_filters(sig[offset], y[offset], comps=2, mode=mode, alpha=alpha)
            return csp_feat(sig[offset], filt), csp_feat(sig[te], filt), csp_feat(sig[va], filt)
        sigs = bands[band_key]
        ftr, fte, fva = [], [], []
        for b in sigs:
            filt = csp_filters(b[offset], y[offset], comps=2, mode=mode, alpha=alpha)
            ftr.append(csp_feat(b[offset], filt))
            fte.append(csp_feat(b[te], filt))
            fva.append(csp_feat(b[va], filt))
        return np.concatenate(ftr, 1), np.concatenate(fte, 1), np.concatenate(fva, 1)

    res = {'scope': 'CSBrain protocol dev: train A01-A05 LOSO, val A06-A07 reported; '
                    'test A08-A09 NOT loaded',
           'note': 'training-side only (zero-shot) + EA variants single column (transductive)',
           'configs': {}, 'elapsed_s': None}
    va_all = np.where(va_mask)[0]
    tr_all = np.where(tr_mask)[0]
    for name, bkey, mode, alpha, kind, transductive in configs:
        prob = np.zeros((len(y), 4))
        for s in TRAIN:
            te = np.where((subj == s) & tr_mask)[0]
            offset = np.where(tr_mask & (subj != s))[0]
            ftr, fte, _ = make_feats(bkey, mode, alpha, offset, te, va_all)
            m = clf(kind).fit(ftr, y[offset])
            prob[te] = m.predict_proba(fte)
        pred = prob[tr_mask].argmax(1)
        r = met(y[tr_mask], pred)
        per_subj = {str(s): float(balanced_accuracy_score(y[(subj == s) & tr_mask],
                                                          prob[(subj == s) & tr_mask].argmax(1)))
                    for s in TRAIN}
        ftr, _, fva = make_feats(bkey, mode, alpha, tr_all, tr_all, va_all)
        mv = clf(kind).fit(ftr, y[tr_all])
        r['val_ba'] = float(balanced_accuracy_score(y[va_mask], mv.predict(fva)))
        r['per_subject_ba'] = per_subj
        r['transductive'] = transductive
        res['configs'][name] = r
        print(f'{name}: LOSO {r["ba"]:.4f} | val {r["val_ba"]:.4f}', flush=True)

    res['elapsed_s'] = round(time.time() - t0, 1)
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    best = max(((k, v['ba'], v['val_ba']) for k, v in res['configs'].items()
                if not v['transductive']), key=lambda t: t[1])
    print('best zero-shot LOSO:', best, '| elapsed', res['elapsed_s'], flush=True)
    print('wrote', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
