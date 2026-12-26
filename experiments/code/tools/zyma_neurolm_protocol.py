#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_neurolm_protocol.py — Zyma Workload，按 **NeuroLM 公开协议**重切重评（dev-only）。

对外协议来源（2026-11-14 实测，见 notes/alignment-inventory-2026-11-14.md）：
`https://raw.githubusercontent.com/935963004/NeuroLM/main/dataset_maker/prepare_workload.py`
  - 通道：drop `EEG A2-A1` + `ECG ECG` → 19 EEG；
  - 滤波：0.1–75 Hz + 50 Hz notch + 重采样 **200 Hz**；
  - 切片：**最后 60 s**（`signals[:, -60*200:]`）；
  - 窗口：**4 s 窗、hop 2 s、29 窗/文件**（`BuildEvents`: start=i*400, 长 800）；
  - 标签：文件级（`_1`=rest=0，`_2`=task=1）；样本=窗；
  - split：`edf_files[:52] / [52:62] / [62:]`（**推断**=按文件名字典序 → 被试 00–25 / 26–30 / 31–35）。

**本脚本只跑 dev**：被试 00–25（train 池）与 26–30（val），**绝不读 31–35**。
输出：窗口级与文件级两类指标（对齐他们的窗级评估单位，同时保留我们的文件级主口径）。

用法：
    uv run --extra science python tools/zyma_neurolm_protocol.py --out runs/<rid>/neurolm_protocol.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, tf2sos, welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path('/home/argonaut/DataDisk/Mental load/eeg-during-mental-arithmetic-tasks-1.0.0')
FS_SRC = 500.0
FS = 200.0                       # NeuroLM 重采样目标
DUR_S = 60.0                     # 最后 60 s
WIN_S, HOP_S = 4.0, 2.0          # NeuroLM：4 s 窗、hop 2 s → 29 窗/文件
NW = 29                          # 每文件窗数（NeuroLM BuildEvents）
CH = ['Fp1', 'Fp2', 'F3', 'F4', 'F7', 'F8', 'T3', 'T4', 'C3', 'C4',
      'T5', 'T6', 'P3', 'P4', 'O1', 'O2', 'Fz', 'Cz', 'Pz']
BANDS = [('delta', 1.0, 4.0), ('theta', 4.0, 8.0), ('alpha', 8.0, 13.0),
         ('beta', 13.0, 30.0), ('gamma', 30.0, 45.0)]
FEATURE_SETS = ['bp95', 'tan5', 'bp95_tan5']
MODELS = ['logreg', 'lda']

TRAIN = list(range(0, 26))   # 52 文件
VAL = list(range(26, 31))    # 10 文件
TEST = list(range(31, 36))   # 10 文件 —— 本脚本禁止读取


def read_last60(path: Path) -> np.ndarray:
    """EDF → 19 EEG，0.1–75 Hz + 50 Hz notch，200 Hz，最后 60 s。返回 (19, 12000)。"""
    import mne
    raw = mne.io.read_raw_edf(str(path), preload=True, verbose='ERROR')
    idx = []
    for c in CH:
        name = f'EEG {c}'
        if name not in raw.ch_names:
            hits = [n for n in raw.ch_names if n.strip().upper() == name.upper()
                    or n.strip().upper().endswith(' ' + c.upper())]
            if not hits:
                raise RuntimeError(f'{path.name}: 找不到通道 {c}; 现有 {raw.ch_names}')
            name = hits[0]
        idx.append(raw.ch_names.index(name))
    x = raw.get_data(picks=idx)
    raw.close()
    # 与 NeuroLM 同顺序：bandpass 0.1–75 → notch 50 → resample 200
    sos = butter(4, [0.1, 75.0], btype='bandpass', fs=FS_SRC, output='sos')
    x = sosfiltfilt(sos, x, axis=1)
    b, a = iirnotch(50.0, 30.0, fs=FS_SRC)
    x = sosfiltfilt(tf2sos(b, a), x, axis=1)
    x = resample_poly(x, up=2, down=5, axis=1)  # 500 → 200
    n = int(DUR_S * FS)
    if x.shape[1] < n:
        raise RuntimeError(f'{path.name}: 只有 {x.shape[1] / FS:.1f}s，不足 60 s')
    return x[:, -n:]


def windows(seg: np.ndarray) -> np.ndarray:
    """(19,12000) → (29,19,800)：start = i*400（与 NeuroLM BuildEvents 一致）。"""
    win, hop = int(WIN_S * FS), int(HOP_S * FS)
    starts = [i * hop for i in range(NW)]
    assert starts[-1] + win <= seg.shape[1], (starts[-1], seg.shape[1])
    return np.stack([seg[:, s:s + win] for s in starts]).astype(np.float64)


def welch_bandpower(w: np.ndarray) -> np.ndarray:
    f, pxx = welch(w, fs=FS, nperseg=int(FS), noverlap=int(FS) // 2, axis=-1)
    out = np.empty((w.shape[0], len(BANDS), w.shape[1]))
    for b, (_, lo, hi) in enumerate(BANDS):
        m = (f >= lo) & (f < hi)
        out[:, b, :] = pxx[:, :, m].sum(axis=-1)
    return out


def tangent(covs: np.ndarray) -> np.ndarray:
    n, ch, _ = covs.shape
    iu = np.triu_indices(ch)
    wts = np.full(len(iu[0]), np.sqrt(2.0))
    wts[iu[0] == iu[1]] = 1.0
    out = np.empty((n, len(iu[0])))
    for i in range(n):
        ev, evec = np.linalg.eigh(covs[i])
        logc = (evec * np.log(np.maximum(ev, 1e-12))) @ evec.T
        out[i] = logc[iu] * wts
    return out


def block_cov(x: np.ndarray) -> np.ndarray:
    n, ch, t = x.shape
    z = x - x.mean(axis=-1, keepdims=True)
    covs = np.einsum('nct,ndt->ncd', z, z) / (t - 1)
    reg = 1e-6 * np.maximum(np.trace(covs, axis1=1, axis2=2) / ch, 1e-20)
    covs += reg[:, None, None] * np.eye(ch)[None]
    return covs


def features(seg: np.ndarray) -> dict[str, np.ndarray]:
    w = windows(seg)
    bp = welch_bandpower(w)
    logbp = np.log10(np.maximum(bp, 1e-20)).transpose(0, 2, 1).reshape(len(w), -1)
    tans = []
    for _, lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype='bandpass', fs=FS, output='sos')
        fb = sosfiltfilt(sos, seg, axis=1)
        fw = np.stack([fb[:, i * int(HOP_S * FS): i * int(HOP_S * FS) + int(WIN_S * FS)]
                       for i in range(29)])
        tans.append(tangent(block_cov(fw)))
    tan5 = np.concatenate(tans, axis=1)
    return {'bp95': logbp, 'tan5': tan5, 'bp95_tan5': np.concatenate([logbp, tan5], axis=1)}


def clf(kind: str):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))
    return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))


def metrics(y, p, prob) -> dict:
    out = {
        'n': int(len(y)),
        'ba': float(balanced_accuracy_score(y, p)),
        'kappa': float(cohen_kappa_score(y, p)),
        'weighted_f1': float(f1_score(y, p, average='weighted')),
        'recall': [float(recall_score(y, p, labels=[k], average='macro', zero_division=0))
                   for k in (0, 1)],
        'confusion': confusion_matrix(y, p, labels=[0, 1]).tolist(),
    }
    if prob is not None and len(set(np.asarray(y).tolist())) > 1:
        out['auc'] = float(roc_auc_score(y, prob))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', default=None, help='特征缓存 npz（可选）')
    args = ap.parse_args(argv)
    t0 = time.time()

    all_files = sorted(DATA.glob('Subject*.edf'))
    assert len(all_files) == 72, len(all_files)
    files = [p for p in all_files if int(p.stem.split('_')[0].replace('Subject', '')) in TRAIN + VAL]
    assert len(files) == 62, len(files)
    print(f'reading {len(files)} dev files (test subjects {TEST} NOT loaded)', flush=True)

    cache = Path(args.cache) if args.cache else Path(args.out).parent / 'features_neurolm.npz'
    per_file = {}
    if cache.exists():
        d = np.load(cache)
        names = [k[2:] for k in d.files if k.startswith('X_')]
        start = 0
        for i, fn in enumerate([str(x) for x in d['file_names']]):
            stem = Path(fn).stem
            subj, cond = int(stem.split('_')[0].replace('Subject', '')), int(stem.split('_')[1])
            nw = 29
            per_file[(subj, cond)] = {n: d['X_' + n][start:start + nw] for n in names}
            start += nw
        print(f'loaded cache {cache}', flush=True)
    else:
        store = {k: [] for k in FEATURE_SETS}
        names = []
        for p in files:
            stem = p.stem
            subj, cond = int(stem.split('_')[0].replace('Subject', '')), int(stem.split('_')[1])
            seg = read_last60(p)
            fe = features(seg)
            per_file[(subj, cond)] = fe
            for k in FEATURE_SETS:
                store[k].append(fe[k])
            names.append(p.name)
            print(f'{p.name} ok ({seg.shape[1] / FS:.0f}s)', flush=True)
        np.savez_compressed(cache, file_names=np.array(names),
                            **{f'X_{k}': np.concatenate(v, axis=0) for k, v in store.items()})
        print(f'saved cache {cache}', flush=True)

    # 禁止读 test：任何掩码都只来自 TRAIN ∪ VAL
    assert not any(s in TEST for s in TRAIN + VAL)

    def stack(subjects):
        keys = [(s, c) for s in subjects for c in (1, 2)]
        file_y = np.array([0 if c == 1 else 1 for (_, c) in keys])
        win_y = np.repeat(file_y, NW)
        out = {}
        for k in FEATURE_SETS:
            out[k] = np.concatenate([per_file[key][k] for key in keys], axis=0)
        return out, win_y, file_y, keys

    res = {'protocol': 'NeuroLM/Zyma: 19 EEG, 0.1-75+notch50, 200 Hz, last 60 s, 4 s/hop2 s, 29 windows/file',
           'fs': FS, 'win_s': WIN_S, 'hop_s': HOP_S, 'dur_s': DUR_S,
           'subjects_train': TRAIN, 'subjects_val': VAL, 'subjects_test': 'NOT READ',
           'splits': {}}

    Xdev, ydev_win, ydev_file, keys_dev = stack(TRAIN)

    # (1) 固定先验配置（不看 val）：bp95+logreg，LOSO-26（train 被试 00–25）
    for feat in FEATURE_SETS:
        for model in MODELS:
            X = Xdev[feat]
            prob_win = np.zeros(len(ydev_win))
            win_owner = np.repeat(np.arange(len(keys_dev)), NW)
            for s in TRAIN:
                tidx = [i for i, k in enumerate(keys_dev) if k[0] == s]
                te_mask = np.isin(win_owner, tidx)
                tr_mask = ~te_mask
                m = clf(model).fit(X[tr_mask], ydev_win[tr_mask])
                prob_win[te_mask] = m.predict_proba(X[te_mask])[:, 1]
            files_y, files_p = [], []
            for fidx, (s, c) in enumerate(keys_dev):
                sel = np.repeat(np.arange(len(keys_dev)), NW) == fidx
                files_y.append(0 if c == 1 else 1)
                files_p.append(prob_win[sel].mean())
            files_y, files_p = np.array(files_y), np.array(files_p)
            res['splits'][f'dev_loso_window_{feat}_{model}'] = metrics(ydev_win, (prob_win > 0.5).astype(int), prob_win)
            res['splits'][f'dev_loso_file_{feat}_{model}'] = metrics(files_y, (files_p > 0.5).astype(int), files_p)
            if (feat, model) == ('bp95', 'logreg'):
                res['dev_loso_file_bp95_logreg_per_subject_ba'] = {
                    str(s): float(balanced_accuracy_score(
                        files_y[[i for i, k in enumerate(keys_dev) if k[0] == s]],
                        (files_p[[i for i, k in enumerate(keys_dev) if k[0] == s]] > 0.5).astype(int)))
                    for s in TRAIN}
        print(f'dev LOSO done: {feat}', flush=True)

    # (2) val 选型（只用 val 的 5 被试做选择，train 训练）→ 给出「若将来一次性 test 会选什么」
    best = None
    for feat in FEATURE_SETS:
        for model in MODELS:
            Xtr = np.concatenate([per_file[(s, c)][feat] for s in TRAIN for c in (1, 2)])
            ytr = np.repeat([0 if c == 1 else 1 for s in TRAIN for c in (1, 2)], NW)
            Xva = np.concatenate([per_file[(s, c)][feat] for s in VAL for c in (1, 2)])
            yva = np.repeat([0 if c == 1 else 1 for s in VAL for c in (1, 2)], NW)
            m = clf(model).fit(Xtr, ytr)
            pv = m.predict_proba(Xva)[:, 1]
            # 文件级
            fp, fy = [], []
            off = 0
            for s in VAL:
                for c in (1, 2):
                    n = per_file[(s, c)][feat].shape[0]
                    fp.append(pv[off:off + n].mean()); off += n
                    fy.append(0 if c == 1 else 1)
            mf = metrics(np.array(fy), (np.array(fp) > 0.5).astype(int), np.array(fp))
            res['splits'][f'val_file_{feat}_{model}'] = mf
            if best is None or mf['ba'] > best[1]:
                best = (f'{feat}_{model}', mf['ba'], feat, model)
    res['val_selection'] = {'best': best[0], 'val_file_ba': best[1]}

    # (3) val 选出配置的「LOSO-31」稳定性（train+val 全部留一；只作 dev 参考，不参与选择）
    feat, model = best[2], best[3]
    keys31 = [(s, c) for s in TRAIN + VAL for c in (1, 2)]
    X31 = np.concatenate([per_file[k][feat] for k in keys31])
    file_y31 = np.array([0 if c == 1 else 1 for (_, c) in keys31])
    win_y31 = np.repeat(file_y31, NW)
    owner31 = np.repeat(np.arange(len(keys31)), NW)
    prob31 = np.zeros(len(win_y31))
    for s in TRAIN + VAL:
        tidx = [i for i, k in enumerate(keys31) if k[0] == s]
        te = np.isin(owner31, tidx)
        m = clf(model).fit(X31[~te], win_y31[~te])
        prob31[te] = m.predict_proba(X31[te])[:, 1]
    files_p31 = np.array([prob31[owner31 == fidx].mean() for fidx in range(len(keys31))])
    res['splits']['dev_loso31_window_best'] = metrics(win_y31, (prob31 > 0.5).astype(int), prob31)
    res['splits']['dev_loso31_file_best'] = metrics(file_y31, (files_p31 > 0.5).astype(int), files_p31)

    res['note_selected_config_dev_only'] = (
        f'val 选出 {best[0]}（val 文件级 BA {best[1]:.4f}）；同协议一次性 test（31–35）'
        '留到预注册轮，本脚本不读')
    res['elapsed_s'] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print('wrote', args.out, f'{res["elapsed_s"]}s')


if __name__ == '__main__':
    main(sys.argv[1:])
