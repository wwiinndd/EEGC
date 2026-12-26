#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_spsw_crop.py — TUEV spsw 可学性：**窗口裁剪 / 通道聚焦**探针（train-only）。

## 本轮新事实（先记下，决定后续）

TUEV_refine 的 pkl 窗口数 = `.rec` 标注条数 = **113,353 条 1:1**（train 83,932 / eval 29,421），
且 pkl 的 label id **就是** `.rec` 第 4 列：`1=spsw, 2=gped, 3=pled, 4=eyem, 5=artf, 6=bckg`
（全量计数逐类完全一致：1212/15931/8182/1399/13257/73372）。
→ **“按 .rec 事件级重切”不会产生新数据**：每条 1 s 标注已经对应一个 2 s 窗，
   能做的只是**改裁剪位置/长度**与**聚焦标注通道**。所以本探针直接测这两件事。

## 预注册（跑之前写死）

- 只用 **train**（`processed_train/*.pkl`），按**患者**（文件名前缀）分组 5 折 CV；
  **不读 eval**（TUEV eval 已在 exp100/127 用过一次）；
- 目标：**spsw(1) vs 其余 5 类** 二分类；
- 裁剪（500 Hz，2 s 窗 = 1000 采样）：
  - `full`：`[0:1000]`
  - `center1s`：`[250:750]`
  - `center0.5s`：`[375:625]`
  - `onset1s`：`[0:500]`（若标注窗以事件起点对齐，这是最该看的）
  - `offset1s`：`[500:1000]`
- 特征：16 导 × 5 频带 log 功率（80）+ **标注通道**（`offending_channel`）的 5 频带 log 功率、
  std、max|x|、二阶差分锐度、20–45 Hz 占比（共 10）= 90 维；LDA(lsqr, shrinkage)；
- 指标：患者分组 5 折 **AUC / BA**；同时报 `class_weight=balanced` 的 logreg 作为对照；
- 判定：若没有任何裁剪把 spsw AUC 拉到 ≥ .75，**明确放弃 window-level spsw**（TUEV 定稿 .5435）。

用法：`uv run --extra science python tools/tuev_spsw_crop.py --out runs/exp136-tuev-spsw-crop-20261113/crop.json`
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
BASE = Path('/home/argonaut/DataDisk/Event/TUEV/v2.0.1/TUEV_refine/processed_train')
FS = 500.0
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
CROPS = {'full': (0, 1000), 'center1s': (250, 750), 'center0.5s': (375, 625),
         'onset1s': (0, 500), 'offset1s': (500, 1000)}
SPSE = 1  # spsw


def bandpower(x, sf=FS):
    """(ch, t) → (ch, 5) 功率（Welch, 0.5 s 段）。"""
    from scipy.signal import welch
    nperseg = min(256, x.shape[-1])
    f, p = welch(x, fs=sf, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    return np.stack([p[:, (f >= lo) & (f < hi)].mean(axis=-1) if (f >= lo).any()
                     else np.zeros(x.shape[0]) for lo, hi in BANDS], axis=-1)


def feats(sig, ch):
    """sig (16,1000); ch = 标注通道（0-based）。返回 90 维。"""
    out = []
    for name, (a, b) in CROPS.items():
        x = sig[:, a:b]
        bp = np.log10(np.maximum(bandpower(x), 1e-20))          # (16,5)
        xc = x[ch % sig.shape[0]]
        bpc = np.log10(np.maximum(bandpower(xc[None, :])[0], 1e-20))
        d2 = np.diff(xc, n=2)
        extra = [np.log10(np.std(xc) + 1e-20), np.log10(np.abs(xc).max() + 1e-20),
                 np.log10(np.std(d2) + 1e-20), bpc[4] - bpc[0]]
        out.append(np.concatenate([bp.reshape(-1), bpc, extra]))
    return np.concatenate(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-files', type=int, default=0)
    args = ap.parse_args(argv)
    t0 = time.time()

    files = sorted(BASE.glob('*.pkl'))
    if args.max_files:
        files = files[:args.max_files]
    X, y, g = [], [], []
    for k, p in enumerate(files):
        d = pickle.load(open(p, 'rb'))
        sig = d['signal'].astype(np.float64)
        ch = int(np.atleast_1d(d['offending_channel'])[0]) - 1
        X.append(feats(sig, ch))
        y.append(int(np.atleast_1d(d['label'])[0]))
        g.append(p.name.split('_')[0])
        if (k + 1) % 20000 == 0:
            print(f'  loaded {k + 1}/{len(files)}', flush=True)
    X, y, g = np.asarray(X, dtype=np.float32), np.asarray(y), np.asarray(g)
    print('X', X.shape, 'labels', dict(sorted(Counter(y.tolist()).items())),
          'patients', len(set(g.tolist())), flush=True)

    yb = (y == SPSE).astype(int)
    out = {'schema': 'tuev_spsw_crop/v1', 'n_train': int(len(y)),
           'label_counts': {int(k): int(v) for k, v in sorted(Counter(y.tolist()).items())},
           'n_spsw': int(yb.sum()), 'spsw_rate': float(yb.mean()),
           'crops': list(CROPS), 'note': 'train-only, patient-grouped CV; eval not read'}

    results = {}
    for kind in ('lda', 'logreg'):
        pred = np.zeros(len(y), dtype=int)
        prob = np.zeros(len(y))
        per_fold = []
        for tr, te in GroupKFold(n_splits=5).split(X, yb, groups=g):
            mdl = (make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
                   if kind == 'lda' else
                   make_pipeline(StandardScaler(),
                                 LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced')))
            mdl.fit(X[tr], yb[tr])
            prob[te] = mdl.predict_proba(X[te])[:, 1]
            per_fold.append(float(roc_auc_score(yb[te], prob[te])))
        results[kind] = {'auc': float(roc_auc_score(yb, prob)),
                         'auc_per_fold': per_fold,
                         'ba_at_0.5': float(balanced_accuracy_score(yb, (prob >= .5).astype(int)))}
        print(kind, results[kind], flush=True)
    out['results'] = results

    # 各裁剪的边际贡献：单独只留某个 crop 的特征块做同一 CV（块长 90）
    block = len(X[0]) // len(CROPS)
    out['per_crop_lda'] = {}
    for i, name in enumerate(CROPS):
        sl = slice(i * block, (i + 1) * block)
        prob = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X, yb, groups=g):
            mdl = make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
            mdl.fit(X[tr, sl], yb[tr])
            prob[te] = mdl.predict_proba(X[te, sl])[:, 1]
        out['per_crop_lda'][name] = float(roc_auc_score(yb, prob))
        print('crop', name, round(out['per_crop_lda'][name], 4), flush=True)

    out['runtime_s'] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('wrote', args.out, 'in', out['runtime_s'], 's', flush=True)


if __name__ == '__main__':
    main()
