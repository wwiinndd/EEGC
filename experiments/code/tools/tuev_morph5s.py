#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_morph5s.py — TUEV 同协议（5 s / 16 双极 / 200 Hz）**形态特征**缓存（dev 优化用）。

动机：R11 证明决策层（类权重/两阶段/上下文）救不了 spsw；问题在**表示**——
5 s 窗把 1 s 的 spike/sharp-wave 事件放在 ±2 s 边带中间，被稀释。
本脚本给每个 5 s 窗额外算两个区域（**全长 5 s** 与 **中心 1 s**）的逐导形态特征：
  log var（activity）、mobility、complexity、line length、过零率、峰峰值、峰度 → 7 × 16 导 × 2 区域 = 224 维。
不改窗/划分/评估单位（预测仍是 5 s 窗），只换表示。

输出：`morph5s.npz`（X_morph 224 维 + 与 exp143 相同的行序）。
**test 窗同样只进缓存、不训练**（与 exp143 相同处理）。

用法：uv run --extra science python tools/tuev_morph5s.py --out runs/<rid>/morph5s.npz --workers 10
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
REGIONS = {'full': (0, 1000), 'center': (450, 650)}


def morph_block(w: np.ndarray) -> np.ndarray:
    """w (n,16,1000) 或 (16,1000) → 形态特征（7/区域/导）。"""
    single = w.ndim == 2
    if single:
        w = w[None]
    outs = []
    for name, (a, b) in REGIONS.items():
        seg = w[:, :, a:b]
        d = np.diff(seg, axis=-1)
        var = seg.var(axis=-1) + 1e-12
        activity = np.log10(var)
        mobility = np.sqrt(d.var(axis=-1) / var)
        dd = np.diff(seg, n=2, axis=-1)
        complexity = np.sqrt(np.abs(dd).var(axis=-1) / (d.var(axis=-1) + 1e-12)) / (mobility + 1e-12)
        line = np.abs(d).mean(axis=-1)
        zcr = (np.abs(np.diff(np.signbit(seg), axis=-1))).mean(axis=-1)
        p2p = np.log10(seg.max(axis=-1) - seg.min(axis=-1) + 1e-12)
        z = (seg - seg.mean(axis=-1, keepdims=True)) / (seg.std(axis=-1, keepdims=True) + 1e-12)
        kurt = (z ** 4).mean(axis=-1)
        outs.append(np.stack([activity, mobility, complexity, line, zcr, p2p, kurt], axis=-1))
    feats = np.concatenate([o.reshape(len(w), -1) for o in outs], axis=1)  # (n, 2*16*7)
    return feats[0] if single else feats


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
        ev = np.atleast_2d(np.genfromtxt(fname[:-3] + 'rec', delimiter=','))
        times = np.arange(bp.shape[1]) / FS
        starts = np.searchsorted(times, ev[:, 1])
        ends = np.searchsorted(times, ev[:, 2])
        n = len(ev)
        if n == 0:
            return {'file': fname, 'error': 'no events', 'nwin': 0}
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
        F = np.empty((n, 224), dtype=np.float32)
        chunk = 256
        for i in range(0, n, chunk):
            F[i:i + chunk] = morph_block(wins[i:i + chunk])
        return {'X_morph': F, 'nwin': int(n), 'error': None,
                'sec': round(time.time() - t0, 1)}
    except Exception as e:  # noqa: BLE001
        return {'file': fname, 'error': f'{type(e).__name__}: {e}', 'nwin': 0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=10)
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
                ok = sum(1 for r2 in results if r2.get('X_morph') is not None)
                print(f'  {k}/{len(files)} ok={ok} {time.time()-t0:.0f}s', flush=True)
    ok = [r for r in results if r.get('X_morph') is not None]
    errs = [r for r in results if r.get('X_morph') is None]
    print(f'ok {len(ok)} errors {len(errs)}', flush=True)
    X = np.concatenate([r['X_morph'] for r in ok], axis=0)
    nwin = np.array([r['nwin'] for r in ok])
    names = np.array([os.path.basename(r['file_path']) for r in ok])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X_morph=X, nwin=nwin, file_names=names)
    summary = {'n_files_ok': len(ok), 'n_errors': len(errs), 'n_windows': int(len(X)),
               'errors': [{'file': os.path.basename(r['file_path']), 'error': r['error']}
                          for r in errs], 'elapsed_s': round(time.time() - t0, 1)}
    Path(args.out).with_suffix('.summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
