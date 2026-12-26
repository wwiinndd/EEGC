#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuab_channel_ablate.py — TUAB **train-only** 通道子集消融（不读 eval）。

问题（2026-11-14）：我们 TUAB 用 23 导（19 个 10-20 + A1/A2 + T1/T2），
其中 A1/A2（耳）与 T1/T2（颞）不是必要脑电导，且与 TUSL（我们只用 19 导）不一致。
本脚本只在 **train**（病人分组 5 折）上比较通道子集，回答「丢掉这些导会不会掉」。
**不读 eval 标签/预测**（eval 已被 B/E3/F 复用，不能再碰）。

数据：`runs/exp069-tuab-win40-20261112-2150/features.npz`（逐窗 115 维 = 5 频带 × 23 导；
band-major 顺序 = FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T3 T4 T5 T6 A1 A2 FZ CZ PZ T1 T2）。

用法：`uv run --extra science python tools/tuab_channel_ablate.py --out runs/exp140-tuab-channel-ablate-20261114/ablate.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.tuab_rf import patient_of  # noqa: E402

CH = ['FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7', 'F8',
      'T3', 'T4', 'T5', 'T6', 'A1', 'A2', 'FZ', 'CZ', 'PZ', 'T1', 'T2']
IDX = {c: i for i, c in enumerate(CH)}
SUBSETS = {
    'all23': [i for i in range(23)],
    'no_ears(21)': [i for c, i in IDX.items() if c not in ('A1', 'A2')],
    'no_ears_T1T2(19)': [i for c, i in IDX.items() if c not in ('A1', 'A2', 'T1', 'T2')],
    'ears_only(2)': [IDX['A1'], IDX['A2']],
    'T1T2_only(2)': [IDX['T1'], IDX['T2']],
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='runs/exp069-tuab-win40-20261112-2150/features.npz')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    d = np.load(args.cache, allow_pickle=True)
    X, y, r = d['Xtr'], d['ytr'], d['rtr']
    assert X.shape[1] == 115, X.shape
    pat = np.array([patient_of(str(x)) for x in r])
    X5 = X.reshape(len(X), 5, 23)   # (n, band, channel)
    out = {'schema': 'tuab_channel_ablate/v1', 'protocol': 'train-only; GroupKFold(5) by patient; '
           'logreg(C=1, balanced); window-level; eval not read',
           'n': int(len(X)), 'patients': int(len(set(pat.tolist()))), 'results': {}}
    for name, chans in SUBSETS.items():
        F = X5[:, :, chans].reshape(len(X), -1)
        bas = []
        for tr, te in GroupKFold(n_splits=5).split(F, y, pat):
            m = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=1000, C=1.0, class_weight='balanced'))
            m.fit(F[tr], y[tr])
            bas.append(float(balanced_accuracy_score(y[te], m.predict(F[te]))))
        out['results'][name] = {'dim': int(F.shape[1]), 'cv_ba_mean': float(np.mean(bas)),
                                'cv_ba_std': float(np.std(bas)), 'folds': bas}
        print(f'{name:20s} d={F.shape[1]:3d} CV BA={np.mean(bas):.4f} ± {np.std(bas):.4f}', flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()
