#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuab_morph.py — TUAB 形态特征缓存（16 双极 / 10 s / 200 Hz）。

动机：TUEV 的经验——形态特征（line length/Hjorth/峰度）比频带功率强。
TUAB 的「异常」是整段 record 的临床判读，但局部瞬态（慢波、尖波、伪迹）仍可能被形态特征捕捉。

每个 10 s 窗、逐导（16）：
  log var（activity）、mobility、complexity、line length、过零率、log 峰峰值、峰度、
  **后半/前半 line length 比**（时间动态）→ 8 × 16 = 128 维。
另加跨导相关矩阵均值/标准差 → 2 维。合计 130 维。

输出：`morph_tuab.npz`（X_morph130 + nwin + file_names），与 exp154 行序按文件对齐。
**test recordings 只进缓存、不训练。**

用法：uv run --extra science python tools/tuab_morph.py --out runs/<rid>/morph_tuab.npz --workers 12
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path('/home/argonaut/DataDisk/Abnormal/TUAB/edf')
FS = 200.0
WIN = 2000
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


def morph(w: np.ndarray) -> np.ndarray:
    """w (n,16,2000) → (n,130)。"""
    d = np.diff(w, axis=-1)
    var = w.var(axis=-1) + 1e-12
    activity = np.log10(var)
    mobility = np.sqrt(d.var(axis=-1) / var)
    dd = np.diff(w, n=2, axis=-1)
    complexity = np.sqrt(np.abs(dd).var(axis=-1) / (d.var(axis=-1) + 1e-12)) / (mobility + 1e-12)
    line = np.abs(d).mean(axis=-1)
    zcr = np.abs(np.diff(np.signbit(w), axis=-1)).mean(axis=-1)
    p2p = np.log10(w.max(axis=-1) - w.min(axis=-1) + 1e-12)
    z = (w - w.mean(axis=-1, keepdims=True)) / (w.std(axis=-1, keepdims=True) + 1e-12)
    kurt = (z ** 4).mean(axis=-1)
    half = w.shape[-1] // 2
    ll1 = np.abs(np.diff(w[:, :, :half], axis=-1)).mean(axis=-1)
    ll2 = np.abs(np.diff(w[:, :, half:], axis=-1)).mean(axis=-1)
    ratio = np.log10((ll2 + 1e-12) / (ll1 + 1e-12))
    feats = np.stack([activity, mobility, complexity, line, zcr, p2p, kurt, ratio], axis=-1)  # (n,16,8)
    flat = feats.reshape(w.shape[0], -1)
    zz = (w - w.mean(axis=-1, keepdims=True)) / (w.std(axis=-1, keepdims=True) + 1e-12)
    corr = np.einsum('nct,ndt->ncd', zz, zz) / zz.shape[-1]
    iu = np.triu_indices(16, 1)
    cc = corr[:, iu[0], iu[1]]
    return np.concatenate([flat, np.stack([cc.mean(axis=1), cc.std(axis=1)], axis=1)], axis=1)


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
        bp = np.stack([x[idx[a]] - x[idx[b]] for a, b in BIPOLAR])
        n = bp.shape[1] // WIN
        if n == 0:
            return {'file': fname, 'error': 'short', 'nwin': 0}
        wins = np.stack([bp[:, i * WIN:(i + 1) * WIN] for i in range(n)])
        F = np.empty((n, 130), dtype=np.float32)
        for i in range(0, n, 256):
            F[i:i + 256] = morph(wins[i:i + 256])
        return {'X_morph': F, 'nwin': int(n), 'error': None, 'sec': round(time.time() - t0, 1)}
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
        for label in ('normal', 'abnormal'):
            for p in sorted((ROOT / split / label / '01_tcp_ar').glob('*.edf')):
                files.append(str(p))
    if args.limit:
        files = files[:args.limit]
    print(f'{len(files)} edf', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_one, f): f for f in files}
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result(); r['file_path'] = futs[fut]
            results.append(r)
            if k % 200 == 0 or k == len(files):
                print(f'  {k}/{len(files)} ok={sum(1 for x in results if x.get("X_morph") is not None)} '
                      f'{time.time()-t0:.0f}s', flush=True)
    ok = [r for r in results if r.get('X_morph') is not None]
    errs = [r for r in results if r.get('X_morph') is None]
    X = np.concatenate([r['X_morph'] for r in ok], axis=0)
    np.savez_compressed(args.out, X_morph=X, nwin=np.array([r['nwin'] for r in ok]),
                        file_names=np.array([os.path.basename(r['file_path']) for r in ok]))
    summary = {'n_files_ok': len(ok), 'n_errors': len(errs), 'n_windows': int(len(X)),
               'errors': [{'file': os.path.basename(r['file_path']), 'error': r['error']} for r in errs],
               'elapsed_s': round(time.time() - t0, 1)}
    Path(args.out).with_suffix('.summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
