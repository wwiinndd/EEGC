#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_protocol_ablation.py — 把「旧 dev .4997」与「部署协议 dev .3800」的差拆成可解释的算子。

**dev-only**：最远读到被试 06/07（部署协议的 val），**绝不读 08–09（test）**。

固定表示池（冻结，不做选择，避免选型方差混淆对比）：exp132 在 dev 上选出的 top-3
  `tangent_lda` / `tangent_logreg` / `csp_lda`，soft-vote 平均概率。它与 .4997 的差异只来自
「不重新做嵌套选型」，会在笔记里注明。

四个 2×2 单元（LOSO over dev 01–06）：
  epoch ∈ {old: 4 s @250 Hz, cs: [2,6] s→800 @200 Hz（CSBrain）}
  EA    ∈ {yes: 按 subject_session 白化（transductive）, no: 零样本}
另加两个「部署形状」单元（train 01–05、eval 06–07，同冻结表示池）：
  cs+noEA（应当接近 exp146 的 .3800）与 old+EA（旧协议形状的对照）。

输出：每个单元的 pooled BA / Kappa / 逐被试 BA；以及从 .4997 到部署数字的**逐步减法**。

用法：`.venv/bin/python tools/bcic2a_protocol_ablation.py --out runs/<rid>/ablation.json`
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, resample, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pipelines'))
from pipelines.primitives import bandpass_epochs, csp_fit, csp_transform  # noqa: E402

BASE = Path('/home/argonaut/DataDisk/Action/BNCI2014_001')
FS_OLD, FS_CS = 250.0, 200.0
DEV = [1, 2, 3, 4, 5, 6]
DSC = ['feet', 'left_hand', 'right_hand', 'tongue']


def load_dev() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = np.load(BASE / 'X.npy').astype(np.float64)
    yraw = np.load(BASE / 'labels.npy')
    rows = list(csv.DictReader(open(BASE / 'meta.csv', encoding='utf-8')))
    subj = np.array([int(r['subject']) for r in rows])
    sess = np.array([r['session'] for r in rows])
    keep = np.isin(subj, DEV + [7])                 # 8/9 = test，绝不读
    y = np.array([DSC.index(v) for v in yraw])
    return X[keep], y[keep], subj[keep], sess[keep]


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0))


def ea(X, groups):
    out = X.copy()
    for g in sorted(set(groups.tolist())):
        idx = np.where(groups == g)[0]
        C = np.zeros((X.shape[1], X.shape[1]))
        for i in idx:
            z = X[i]
            C += z @ z.T / z.shape[1]
        C /= len(idx)
        C += 1e-6 * np.eye(C.shape[0])
        w, V = np.linalg.eigh(C)
        W = V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-9))) @ V.T
        out[idx] = np.einsum('ck,nkt->nct', W, X[idx])
    return out


def tangent(X):
    n, ch, T = X.shape
    iu = np.triu_indices(ch)
    out = np.empty((n, len(iu[0])))
    for i in range(n):
        C = X[i] @ X[i].T / T
        C += 1e-6 * np.eye(ch)
        w, V = np.linalg.eigh(C)
        out[i] = ((V * np.log(np.maximum(w, 1e-9))) @ V.T)[iu]
    return out


def prep_old(X):
    """旧协议：原始 4 s @250 Hz，8–13 / 13–30 带通（order 4, 零相位），8–30 做切空间。"""
    mu = bandpass_epochs(X, FS_OLD, (8.0, 13.0)).astype(np.float32)
    be = bandpass_epochs(X, FS_OLD, (13.0, 30.0)).astype(np.float32)
    wide = bandpass_epochs(X, FS_OLD, (8.0, 30.0)).astype(np.float32)
    return mu, be, wide


def prep_cs(X):
    """CSBrain：去均值 → 0.3–40（5 阶）→ 前 1000 → 800 @200 Hz；再 8–13/13–30/8–30。"""
    X = X - X.mean(axis=-1, keepdims=True)
    sos = butter(5, [0.3, 40.0], btype='bandpass', fs=FS_OLD, output='sos')
    X = sosfiltfilt(sos, X, axis=-1)[:, :, :1000]
    X = resample(X, 800, axis=-1)
    mu = bandpass_epochs(X, FS_CS, (8.0, 13.0)).astype(np.float32)
    be = bandpass_epochs(X, FS_CS, (13.0, 30.0)).astype(np.float32)
    wide = bandpass_epochs(X, FS_CS, (8.0, 30.0)).astype(np.float32)
    return mu, be, wide


def metrics(y, p):
    return {'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted'))}


def plan_probs(mu, be, tan, tr, te, y):
    out = {}
    out['tangent_lda'] = clf('lda').fit(tan[tr], y[tr]).predict_proba(tan[te])
    out['tangent_logreg'] = clf('logreg').fit(tan[tr], y[tr]).predict_proba(tan[te])
    A, B = [], []
    for c in range(4):
        W = csp_fit(mu[tr], (y[tr] == c).astype(int), n_components=1)
        A.append(csp_transform(mu[tr], W)); B.append(csp_transform(mu[te], W))
        W = csp_fit(be[tr], (y[tr] == c).astype(int), n_components=1)
        A.append(csp_transform(be[tr], W)); B.append(csp_transform(be[te], W))
    out['csp_lda'] = clf('lda').fit(np.concatenate(A, 1), y[tr]).predict_proba(np.concatenate(B, 1))
    return out


def run_cell(X, y, subj, sess, epoch: str, use_ea: bool, loso: bool) -> dict:
    mu, be, wide = prep_old(X) if epoch == 'old' else prep_cs(X)
    groups = np.array([f'{s}_{t}' for s, t in zip(subj, sess)])
    if use_ea:
        mu, be, wide = ea(mu, groups), ea(be, groups), ea(wide, groups)
    tan = tangent(wide)
    pred = np.empty(len(y), dtype=int)
    if loso:
        folds = [(np.where(subj != s)[0], np.where(subj == s)[0]) for s in DEV]
    else:
        folds = [(np.where(subj <= 5)[0], np.where(np.isin(subj, [6, 7]))[0])]
    for tr, te in folds:
        probs = plan_probs(mu, be, tan, tr, te, y)
        pred[te] = np.mean([probs[k] for k in probs], axis=0).argmax(1)
    ev = np.isin(subj, DEV) if loso else np.isin(subj, [6, 7])
    per_subj = {}
    for s in sorted(set(subj[ev].tolist())):
        m = (subj == s) & ev
        if m.sum():
            per_subj[str(s)] = float(balanced_accuracy_score(y[m], pred[m]))
    return {**metrics(y[ev], pred[ev]), 'per_subject_ba': per_subj, 'n': int(ev.sum()),
            'epoch': epoch, 'ea': use_ea, 'shape': 'loso6' if loso else 'train1-5/eval6-7'}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    X, y, subj, sess = load_dev()
    assert subj.max() <= 7 and len(X) == 4032, (subj.max(), len(X))   # 7 被试 × 576
    print('loaded dev 01-07', X.shape, flush=True)
    cells = {}
    for epoch in ('old', 'cs'):
        for use_ea in (True, False):
            tag = f'{epoch}_ea{int(use_ea)}'
            cells[tag] = run_cell(X, y, subj, sess, epoch, use_ea, loso=True)
            print(tag, round(cells[tag]['ba'], 4), flush=True)
    for epoch, use_ea in (('cs', False), ('old', True)):
        tag = f'deploy_{epoch}_ea{int(use_ea)}'
        cells[tag] = run_cell(X, y, subj, sess, epoch, use_ea, loso=False)
        print(tag, round(cells[tag]['ba'], 4), flush=True)
    ref = {'old_nested_top3': 0.4997, 'csbrain_protocol_dev_zeroshot': 0.3800,
           'note': '参考值取自已登记 run：exp135/exp138（.4997）、exp146（.3800）'}
    decomp = {
        'anchor_old_nested': 0.4997,
        'minus_ea_effect_old_epoch': 0.4997 - cells['old_ea0']['ba'],
        'minus_epoch_effect_noEA': cells['old_ea0']['ba'] - cells['cs_ea0']['ba'],
        'residual_to_deploy_shape': cells['cs_ea0']['ba'] - cells['deploy_cs_ea0']['ba'],
        'final_ablation_cell': cells['deploy_cs_ea0']['ba'],
    }
    out = {'schema': 'bcic2a_protocol_ablation/v1',
           'scope': 'dev 01-07 only; 08-09 (test) never loaded',
           'frozen_plans': ['tangent_lda', 'tangent_logreg', 'csp_lda'],
           'cells': cells, 'reference': ref, 'decomposition': decomp,
           'caveat': '冻结 top-3（不做嵌套选择）；epoch=cs 单元保留全部 trial（未删 A04T 96）'}
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(decomp, indent=1), flush=True)
    print('wrote', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
