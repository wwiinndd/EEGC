#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_optimize.py — Zyma（NeuroLM 协议）**dev-only** 优化轮（v1.2 选型流程）。

选型流程（预注册 v1.2）：在 **train（被试 00–25）内部 LOSO** 上按 **窗级 BA** 选配置；
val（26–30）只报不选；**test 31–35 不加载**。

候选（全部只用 train 侧统计拟合）：
  - tan5_4s：4 s 窗 × 5 频带切空间（R2 基线）
  - tan5_2s：2 s 窗（hop 2 s）× 5 频带切空间（更细时间分辨率）
  - tan5_both：两者拼接
  - bp_rel：4 s 窗相对频带功率（19×5）
  - tan5_both_brel：三者拼接
  - 模型：logreg（C ∈ {0.1, 0.3, 1, 3}）/ LDA
  - 概率集成：tan5_4s + bp95 两组 logreg 的平均（bp95 用缓存）

用法：
    uv run --extra science python tools/zyma_optimize.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.zyma_neurolm_protocol import (FS, NW, read_last60, tangent, block_cov,  # noqa: E402
                                         windows as win4)

DATA = Path('/home/argonaut/DataDisk/Mental load/eeg-during-mental-arithmetic-tasks-1.0.0')
TRAIN = list(range(0, 26))
VAL = list(range(26, 31))
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]


def clf(kind, C=1.0):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, C=C, class_weight='balanced'))
    return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))


def feats_from_seg(seg: np.ndarray) -> dict[str, np.ndarray]:
    """seg (19,12000) → 多组特征。"""
    out = {}
    # 4 s 窗（29）
    w4 = win4(seg)
    t4 = []
    for lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype='bandpass', fs=FS, output='sos')
        fb = sosfiltfilt(sos, seg, axis=-1)
        wb = np.stack([fb[:, i * 400:i * 400 + 800] for i in range(NW)])
        t4.append(tangent(block_cov(wb)))
    out['tan5_4s'] = np.concatenate(t4, axis=1)
    # 2 s 窗（29，hop 2 s）
    t2 = []
    for lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype='bandpass', fs=FS, output='sos')
        fb = sosfiltfilt(sos, seg, axis=-1)
        wb = np.stack([fb[:, i * 400:i * 400 + 400] for i in range(NW)])
        t2.append(tangent(block_cov(wb)))
    out['tan5_2s'] = np.concatenate(t2, axis=1)
    # 4 s 窗相对频带功率
    f, pxx = welch(w4, fs=FS, nperseg=200, noverlap=100, axis=-1)
    bp = np.empty((NW, len(BANDS), 19))
    for b, (lo, hi) in enumerate(BANDS):
        m = (f >= lo) & (f < hi)
        bp[:, b, :] = pxx[:, :, m].sum(axis=-1)
    rel = bp / np.maximum(bp.sum(axis=1, keepdims=True), 1e-20)
    out['bp_rel'] = np.log10(np.maximum(rel, 1e-20)).transpose(0, 2, 1).reshape(NW, -1)
    return out


def load_features(cache: Path, recompute: bool):
    if cache.exists() and not recompute:
        d = np.load(cache)
        names = [k[2:] for k in d.files if k.startswith('X_')]
        per = {}
        start = 0
        for fn in [str(x) for x in d['file_names']]:
            stem = Path(fn).stem
            subj, cond = int(stem.split('_')[0].replace('Subject', '')), int(stem.split('_')[1])
            per[(subj, cond)] = {n: d['X_' + n][start:start + NW] for n in names}
            start += NW
        return per, {}
    files = sorted(DATA.glob('Subject*.edf'))
    per, meta = {}, []
    for p in files:
        subj = int(p.stem.split('_')[0].replace('Subject', ''))
        if subj not in TRAIN + VAL:
            continue
        cond = int(p.stem.split('_')[1])
        seg = read_last60(p)
        per[(subj, cond)] = feats_from_seg(seg)
        meta.append(p.name)
    order = sorted(per)
    np.savez_compressed(cache, file_names=np.array([f'Subject{s:02d}_{c}' for (s, c) in order]),
                        **{f'X_{k}': np.concatenate([per[key][k] for key in order], axis=0)
                           for k in per[order[0]]})
    return per, {k: v.shape for k, v in per[sorted(per)[0]].items()}


def stack(per, subjects, cols):
    keys = [(s, c) for s in subjects for c in (1, 2)]
    X = np.concatenate([np.concatenate([per[k][c] for c in cols], axis=1) for k in keys], axis=0)
    file_y = np.array([0 if c == 1 else 1 for (_, c) in keys])
    return X, np.repeat(file_y, NW), file_y, keys


def loso(per, cols, kind, C, subjects=TRAIN):
    X, win_y, file_y, keys = stack(per, subjects, cols)
    owner = np.repeat(np.arange(len(keys)), NW)
    prob = np.zeros(len(win_y))
    for s in subjects:
        tidx = [i for i, k in enumerate(keys) if k[0] == s]
        te = np.isin(owner, tidx)
        m = clf(kind, C).fit(X[~te], win_y[~te])
        prob[te] = m.predict_proba(X[te])[:, 1]
    fp = np.array([prob[owner == i].mean() for i in range(len(keys))])
    return {'window_ba': float(balanced_accuracy_score(win_y, (prob > .5).astype(int))),
            'window_auc': float(roc_auc_score(win_y, prob)),
            'file_ba': float(balanced_accuracy_score(file_y, (fp > .5).astype(int))),
            'file_auc': float(roc_auc_score(file_y, fp))}


def val_report(per, cols, kind, C):
    Xtr, ytr, _, _ = stack(per, TRAIN, cols)
    Xva, _, file_y, keys = stack(per, VAL, cols)
    m = clf(kind, C).fit(Xtr, ytr)
    pv = m.predict_proba(Xva)[:, 1]
    fp = np.array([pv[i * NW:(i + 1) * NW].mean() for i in range(len(keys))])
    return {'window_ba': float(balanced_accuracy_score(np.repeat(file_y, NW), (pv > .5).astype(int))),
            'file_ba': float(balanced_accuracy_score(file_y, (fp > .5).astype(int))),
            'file_kappa': float(cohen_kappa_score(file_y, (fp > .5).astype(int)))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--recompute', action='store_true')
    ap.add_argument('--cache', default=None)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else out / 'features_multiscale.npz'
    t0 = time.time()
    per, dims = load_features(cache, args.recompute)

    combos = {
        'tan5_4s': ['tan5_4s'],
        'tan5_2s': ['tan5_2s'],
        'tan5_both': ['tan5_4s', 'tan5_2s'],
        'bp_rel': ['bp_rel'],
        'tan5_both+brel': ['tan5_4s', 'tan5_2s', 'bp_rel'],
    }
    res = {'protocol': 'NeuroLM Zyma (last 60 s, 200 Hz); v1.2 selection = train LOSO (00-25), val reported only',
           'scope': 'subjects 00-30; test 31-35 NOT loaded', 'dims': dims,
           'train_loso': {}, 'val': {}, 'selected': None}
    for name, cols in combos.items():
        for kind in ('logreg', 'lda'):
            Cs = (0.1, 0.3, 1.0, 3.0) if kind == 'logreg' else (1.0,)
            for C in Cs:
                tag = f'{name}_{kind}_C{C:g}' if kind == 'logreg' else f'{name}_{kind}'
                res['train_loso'][tag] = loso(per, cols, kind, C)
                print(f'{tag}: LOSO window {res["train_loso"][tag]["window_ba"]:.4f}', flush=True)
    best = max(res['train_loso'].items(), key=lambda kv: kv[1]['window_ba'])
    res['selected'] = {'config': best[0], 'train_loso': best[1]}
    # 选定配置的 val 报告
    name = best[0]
    if '_C' in name:
        base, cstr = name.rsplit('_C', 1)
        C = float(cstr); kind = 'logreg' if base.endswith('logreg') else 'lda'
        name2 = base.rsplit('_', 1)[0]
    else:
        name2, kind, C = name.rsplit('_', 1)[0], 'lda', 1.0
    cols = combos[name2]
    res['val'][best[0]] = val_report(per, cols, kind, C)
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'zyma_optimize.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'selected': res['selected'], 'val': res['val'],
                      'elapsed': res['elapsed_s']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
