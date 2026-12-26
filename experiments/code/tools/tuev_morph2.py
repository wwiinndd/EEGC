#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_morph2.py — TUEV 5 s 协议「分频带形态 + 事件通道」特征缓存（dev 优化第三轮用）。

在 R21 的 morph224（全长/中心两区域的 7 形态）之外，补：
  1. **分频带中心特征**：δ/θ/α/β/γ 五带滤波后，中心 1 s 的 line length 与 log 能量（16 导 × 2 × 5 = 160）；
  2. **跨导同步性**：16 导两两相关矩阵的均值与标准差（2）；
  3. **事件通道特征**：`.rec` 第 1 列是 offending channel 索引（0-based，对齐 EDF 通道表）
     → 映射到包含它的双极导，取该导的中心 log var / line length / 峰度、全长 line length（4）。
合计 166 维。

输出：`morph2.npz`（X_morph2 + nwin + file_names），与 exp143 行序无关（按文件对齐）。
**test 窗只进缓存、不训练。**

用法：uv run --extra science python tools/tuev_morph2.py --out runs/<rid>/morph2.npz --workers 12
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = '/home/argonaut/DataDisk/Event/TUEV/v2.0.1/edf'
FS = 200.0
WIN = 1000
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
DROP = ['PHOTIC-REF', 'IBI', 'BURSTS', 'SUPPR', 'EEG ROC-REF', 'EEG LOC-REF', 'EEG EKG1-REF',
        'EMG-REF', 'EEG C3P-REF', 'EEG C4P-REF', 'EEG SP1-REF', 'EEG SP2-REF', 'EEG LUC-REF',
        'EEG RLC-REF', 'EEG RESP1-REF', 'EEG RESP2-REF', 'EEG EKG-REF', 'RESP ABDOMEN-REF',
        'ECG EKG-REF', 'PULSE RATE', 'EEG PG2-REF', 'EEG PG1-REF']
DROP += [f'EEG {i}-REF' for i in range(20, 129)]
STD23 = ['EEG FP1-REF', 'EEG FP2-REF', 'EEG F3-REF', 'EEG F4-REF', 'EEG C3-REF', 'EEG C4-REF',
         'EEG P3-REF', 'EEG P4-REF', 'EEG O1-REF', 'EEG O2-REF', 'EEG F7-REF', 'EEG F8-REF',
         'EEG T3-REF', 'EEG T4-REF', 'EEG T5-REF', 'EEG T6-REF', 'EEG A1-REF', 'EEG A2-REF',
         'EEG FZ-REF', 'EEG CZ-REF', 'EEG PZ-REF', 'EEG T1-REF', 'EEG T2-REF']
BIPOLAR = [('EEG FP1-REF', 'EEG F7-REF'), ('EEG F7-REF', 'EEG T3-REF'),
           ('EEG T3-REF', 'EEG T5-REF'), ('EEG T5-REF', 'EEG O1-REF'),
           ('EEG FP2-REF', 'EEG F8-REF'), ('EEG F8-REF', 'EEG T4-REF'),
           ('EEG T4-REF', 'EEG T6-REF'), ('EEG T6-REF', 'EEG O2-REF'),
           ('EEG FP1-REF', 'EEG F3-REF'), ('EEG F3-REF', 'EEG C3-REF'),
           ('EEG C3-REF', 'EEG P3-REF'), ('EEG P3-REF', 'EEG O1-REF'),
           ('EEG FP2-REF', 'EEG F4-REF'), ('EEG F4-REF', 'EEG C4-REF'),
           ('EEG C4-REF', 'EEG P4-REF'), ('EEG P4-REF', 'EEG O2-REF')]


def process_one(fname: str):
    t0 = time.time()
    try:
        import mne
        from fractions import Fraction
        from scipy.signal import butter, resample_poly, sosfiltfilt
        raw = mne.io.read_raw_edf(fname, preload=True, verbose='ERROR')
        drop = [c for c in DROP if c in raw.ch_names]
        if drop:
            raw.drop_channels(drop)
        if set(STD23) - set(raw.ch_names):
            return {'file': fname, 'error': 'missing std ch', 'nwin': 0}
        raw.reorder_channels(STD23)
        orig_names = list(raw.ch_names)
        fs_src = float(raw.info['sfreq'])
        x = raw.get_data(units='uV').astype(np.float32)
        raw.close()
        sos = butter(4, [0.1, 75.0], btype='bandpass', fs=fs_src, output='sos')
        x = sosfiltfilt(sos, x, axis=1).astype(np.float32)
        if abs(fs_src - FS) > 1e-6:
            frac = Fraction(FS / fs_src).limit_denominator(1000)
            x = resample_poly(x, frac.numerator, frac.denominator, axis=1).astype(np.float32)
        idx = {c: i for i, c in enumerate(STD23)}
        bp = np.stack([x[idx[a]] - x[idx[b]] for a, b in BIPOLAR])   # (16,T)
        pair_ch = [{a, b} for a, b in BIPOLAR]

        ev = np.atleast_2d(np.genfromtxt(fname[:-3] + 'rec', delimiter=','))
        n = len(ev)
        if n == 0:
            return {'file': fname, 'error': 'no events', 'nwin': 0}
        times = np.arange(bp.shape[1]) / FS
        starts = np.searchsorted(times, ev[:, 1])
        ends = np.searchsorted(times, ev[:, 2])
        off = bp.shape[1]
        tiled = np.concatenate([bp, bp, bp], axis=1)
        wins = np.empty((n, 16, WIN), dtype=np.float32)
        for i in range(n):
            s = off + int(starts[i]) - 2 * int(FS)
            e = off + int(ends[i]) + 2 * int(FS)
            seg = tiled[:, s:e]
            if seg.shape[1] != WIN:
                seg = seg[:, :WIN] if seg.shape[1] > WIN else np.pad(
                    seg, ((0, 0), (0, WIN - seg.shape[1])))
            wins[i] = seg

        # offending channel → 双极导索引（取第一个包含它的导）
        ch_name_idx = {c: i for i, c in enumerate(orig_names)}
        ch_map = np.zeros(n, dtype=int)
        for i in range(n):
            ci = int(ev[i, 0])
            name = orig_names[ci] if 0 <= ci < len(orig_names) else None
            found = 0
            if name is not None:
                for k, (a, b) in enumerate(BIPOLAR):
                    if name in (a, b):
                        found = k; break
            ch_map[i] = found

        F = np.empty((n, 166), dtype=np.float32)
        chunk = 256
        # 分频带滤波（整段一次）
        tiled_bands = []
        for lo, hi in BANDS:
            sos_b = butter(4, [lo, hi], btype='bandpass', fs=FS, output='sos')
            fb = sosfiltfilt(sos_b, bp, axis=1).astype(np.float32)
            tiled_bands.append(np.concatenate([fb, fb, fb], axis=1))
        for i0 in range(0, n, chunk):
            i1 = min(i0 + chunk, n)
            w = wins[i0:i1]
            cols = []
            # 分频带特征：对**同一窗位置**（3× 平铺，与 wins 完全一致）取中心 1 s
            for bi in range(len(BANDS)):
                ft = tiled_bands[bi]
                segs = np.empty((i1 - i0, 16, WIN), dtype=np.float32)
                for j in range(i0, i1):
                    s = off + int(starts[j]) - 2 * int(FS)
                    e = off + int(ends[j]) + 2 * int(FS)
                    seg = ft[:, s:e]
                    if seg.shape[1] != WIN:
                        seg = seg[:, :WIN] if seg.shape[1] > WIN else np.pad(
                            seg, ((0, 0), (0, WIN - seg.shape[1])))
                    segs[j - i0] = seg
                c = segs[:, :, 450:650]
                ll = np.abs(np.diff(c, axis=-1)).mean(axis=-1)              # (m,16)
                en = np.log10((c ** 2).mean(axis=-1) + 1e-12)               # (m,16)
                cols.append(np.concatenate([ll, en], axis=1))
            # 跨导同步
            flat = w.reshape(i1 - i0, 16, -1)
            z = (flat - flat.mean(axis=-1, keepdims=True)) / (flat.std(axis=-1, keepdims=True) + 1e-9)
            corr = np.einsum('nct,ndt->ncd', z, z) / z.shape[-1]
            iu = np.triu_indices(16, 1)
            cc = corr[:, iu[0], iu[1]]
            sync = np.stack([cc.mean(axis=1), cc.std(axis=1)], axis=1)
            # 事件通道特征
            ev_f = np.empty((i1 - i0, 4), dtype=np.float32)
            for j in range(i0, i1):
                k = ch_map[j]
                seg_c = wins[j, k, 450:650]
                seg_f = wins[j, k]
                ev_f[j - i0] = [np.log10(seg_c.var() + 1e-12),
                                np.abs(np.diff(seg_c)).mean(),
                                ((seg_c - seg_c.mean()) ** 4).mean() / (seg_c.var() ** 2 + 1e-12),
                                np.abs(np.diff(seg_f)).mean()]
            F[i0:i1] = np.concatenate([*cols, sync, ev_f], axis=1)[:, :166]
        return {'X_morph2': F, 'nwin': int(n), 'error': None, 'sec': round(time.time() - t0, 1)}
    except Exception as e:  # noqa: BLE001
        return {'file': fname, 'error': f'{type(e).__name__}: {e}', 'nwin': 0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args(argv)
    t0 = time.time()
    files = []
    for split in ('train', 'eval'):
        for d in sorted(Path(ROOT, split).glob('*')):
            for f in sorted(d.glob('*.edf')):
                files.append(str(f))
    if args.limit:
        files = files[:args.limit]
    print(f'{len(files)} edf', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, f): f for f in files}
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result(); r['file_path'] = futs[fut]
            results.append(r)
            if k % 100 == 0 or k == len(files):
                print(f'  {k}/{len(files)} ok={sum(1 for x in results if x.get("X_morph2") is not None)} '
                      f'{time.time()-t0:.0f}s', flush=True)
    ok = [r for r in results if r.get('X_morph2') is not None]
    errs = [r for r in results if r.get('X_morph2') is None]
    X = np.concatenate([r['X_morph2'] for r in ok], axis=0)
    np.savez_compressed(args.out, X_morph2=X,
                        nwin=np.array([r['nwin'] for r in ok]),
                        file_names=np.array([os.path.basename(r['file_path']) for r in ok]))
    summary = {'n_files_ok': len(ok), 'n_errors': len(errs), 'n_windows': int(len(X)),
               'errors': [{'file': os.path.basename(r['file_path']), 'error': r['error']} for r in errs],
               'elapsed_s': round(time.time() - t0, 1)}
    Path(args.out).with_suffix('.summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
