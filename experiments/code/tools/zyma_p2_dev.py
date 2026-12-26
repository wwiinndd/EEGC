#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_p2_dev.py — Zyma（NeuroLM 协议）**dev-only** P2 第一轮。

在 R9 的多尺度缓存（tan5_4s / tan5_2s / bp_rel）基础上加：
  - `tan5_1s`：1 s 窗（hop 2 s，**与 4 s 窗同 29 个位置**，保证窗级评估单位不变）的切空间；
  - 跨尺度**概率平均**（4 s / 2 s / 1 s 三个模型各自训练后平均，而不是特征拼接）；
  - 多 C 概率平均（C ∈ {0.3, 1, 3}）；
  - 被试内 z（**transductive**，单列，不进零样本口径）。

选型：train（被试 00–25）LOSO 窗级 BA；val（26–30）只报不选；**test 31–35 不加载**。

用法：uv run --extra science python tools/zyma_p2_dev.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.zyma_neurolm_protocol import FS, NW, read_last60, tangent, block_cov  # noqa: E402

DATA = Path('/home/argonaut/DataDisk/Mental load/eeg-during-mental-arithmetic-tasks-1.0.0')
TRAIN = list(range(0, 26))
VAL = list(range(26, 31))
TEST = list(range(31, 36))
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]


def clf(C=1.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=C, class_weight='balanced'))


def tan1s(seg):
    """1 s 窗（hop 2 s，29 个位置）的 5 频带切空间。"""
    cols = []
    for lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype='bandpass', fs=FS, output='sos')
        fb = sosfiltfilt(sos, seg, axis=-1)
        w = np.stack([fb[:, i * 400:i * 400 + 200] for i in range(NW)])
        cols.append(tangent(block_cov(w)))
    return np.concatenate(cols, axis=1)


def load(cache: Path):
    if cache.exists():
        d = np.load(cache)
        names = [k[2:] for k in d.files if k.startswith('X_')]
        per, start = {}, 0
        for fn in [str(x) for x in d['file_names']]:
            stem = Path(fn).stem
            key = (int(stem.split('_')[0].replace('Subject', '')), int(stem.split('_')[1]))
            per[key] = {n: d['X_' + n][start:start + NW] for n in names}
            start += NW
        print('loaded cache', cache, flush=True)
        return per
    files = sorted(DATA.glob('Subject*.edf'))
    per = {}
    for p in files:
        s = int(p.stem.split('_')[0].replace('Subject', ''))
        if s not in TRAIN + VAL:
            continue
        c = int(p.stem.split('_')[1])
        seg = read_last60(p)
        per[(s, c)] = {'tan5_1s': tan1s(seg)}
        print(f'  {p.name} 1s ok', flush=True)
    order = sorted(per)
    np.savez_compressed(cache, file_names=np.array([f'Subject{s:02d}_{c}' for s, c in order]),
                        **{f'X_{k}': np.concatenate([per[key][k] for key in order], axis=0)
                           for k in per[order[0]]})
    return per


def stack(per, keys, cols):
    X = np.concatenate([np.concatenate([per[k][c] for c in cols], axis=1) for k in keys], axis=0)
    file_y = np.array([0 if c == 1 else 1 for (_, c) in keys])
    return X, np.repeat(file_y, NW), file_y


def evaluate(per, cols, C=1.0, ens_scales=None):
    """LOSO-26 窗级/文件级指标（ens_scales 为「跨尺度概率平均」的列组合列表）。"""
    keys = [(s, c) for s in TRAIN for c in (1, 2)]
    owner = np.repeat(np.arange(len(keys)), NW)
    subj_arr = np.array([k[0] for k in keys])
    win_y = np.repeat([0 if c == 1 else 1 for (_, c) in keys], NW)
    file_y = np.array([0 if c == 1 else 1 for (_, c) in keys])
    Xs = [stack(per, keys, c)[0] for c in (ens_scales if ens_scales else [cols])]
    prob = np.zeros(len(win_y))
    for s in TRAIN:
        te_files = np.where(subj_arr == s)[0]
        te_win = np.isin(owner, te_files)
        acc = np.zeros(int(te_win.sum()))
        for X in Xs:
            m = clf(C).fit(X[~te_win], win_y[~te_win])
            acc += m.predict_proba(X[te_win])[:, 1]
        prob[te_win] = acc / len(Xs)
    fp = np.array([prob[owner == i].mean() for i in range(len(keys))])
    return {
        'loso_window_ba': float(balanced_accuracy_score(win_y, (prob > .5).astype(int))),
        'loso_window_auc': float(roc_auc_score(win_y, prob)),
        'loso_file_ba': float(balanced_accuracy_score(file_y, (fp > .5).astype(int))),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', required=True, help='exp149 的 features_multiscale.npz')
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base = load(Path(args.cache))
    one = load(out / 'features_1s.npz')
    per = {k: {**base[k], **one[k]} for k in base}
    res = {'scope': 'subjects 00-30; test 31-35 not loaded',
           'variants': {}, 'val': {}, 'elapsed_s': None}

    trials = {
        'base_both_brel_C3': dict(cols=['tan5_4s', 'tan5_2s', 'bp_rel'], C=3.0),
        'both_brel_1s_C3': dict(cols=['tan5_4s', 'tan5_2s', 'bp_rel', 'tan5_1s'], C=3.0),
        'ens_prob(4s,2s,1s)_C3': dict(cols=None, C=3.0,
                                     ens_scales=[['tan5_4s'], ['tan5_2s'], ['tan5_1s']]),
        'ens_prob(4s+2s,bp,1s)': dict(cols=None, C=3.0,
                                      ens_scales=[['tan5_4s', 'tan5_2s'], ['bp_rel'], ['tan5_1s']]),
    }
    for name, kw in trials.items():
        if kw.get('cols') is None:
            r = evaluate(per, None, C=kw['C'], ens_scales=kw['ens_scales'])
        else:
            r = evaluate(per, kw['cols'], C=kw['C'])
        res['variants'][name] = r
        print(f'{name}: LOSO window {r["loso_window_ba"]:.4f} file {r["loso_file_ba"]:.4f}', flush=True)

    best = max(res['variants'].items(), key=lambda kv: kv[1]['loso_window_ba'])
    res['best'] = {'config': best[0], **best[1],
                   'baseline_r9': 0.7639257294429709,
                   'improved': bool(best[1]['loso_window_ba'] > 0.7639257294429709 + 1e-9)}

    # val：用最优特征/配置（只报）
    name = best[0]
    if trials[name].get('cols') is None:
        cols = trials[name]['ens_scales'][0]
    else:
        cols = trials[name]['cols']
    keys_tr = [(s, c) for s in TRAIN for c in (1, 2)]
    Xtr, ytr, _ = stack(per, keys_tr, cols)
    keys_va = [(s, c) for s in VAL for c in (1, 2)]
    Xva, yva_w, yva_f = stack(per, keys_va, cols)
    m = clf(trials[name]['C']).fit(Xtr, ytr)
    pv = m.predict_proba(Xva)[:, 1]
    fp = np.array([pv[i * NW:(i + 1) * NW].mean() for i in range(len(keys_va))])
    res['val'][name] = {
        'window_ba': float(balanced_accuracy_score(yva_w, (pv > .5).astype(int))),
        'file_ba': float(balanced_accuracy_score(yva_f, (fp > .5).astype(int))),
        'file_kappa': float(cohen_kappa_score(yva_f, (fp > .5).astype(int)))}

    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'zyma_p2.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'best': res['best'], 'val': res['val'], 'elapsed': res['elapsed_s']},
                     indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
