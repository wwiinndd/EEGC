#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_scatter_feat.py — TUEV 5 s 协议上的**固定小波散射特征**（无学习参数，非 DL）。

动机（见 notes/tuev-theory-diag-2026-11-14.md）：
  - 短板是 gped/pled：morph2 上类对 BA .592（AUC .585）；
  - 形态块（morph2）是中心 1 s 的时域统计；散射变换提供**多尺度时频 + 二阶调制**，
    且滤波器全部固定（Morlet 小波，dyadic 尺度），没有可学习参数。

特征（每个窗 16 双极，5 s @200 Hz = 1,000 采样）：
  1. S1：|x * ψ_j|，j=0..5（σ=2^j 采样，中心频率 0.75/σ rad/sample），
     每尺度每导：全窗均值 log、中心 1 s 均值 log、全窗 std → 16×6×3 = 288；
  2. S2：相邻尺度耦合同步性：mean |( |x*ψ_j| ) * ψ_{j+1}| → 16×5 = 80；
  合计 368 维；**只对 train/val 文件计算（官方 eval 不读 EDF）**。

与缓存的对齐：npz 存 `file_names`/`nwin`/`y`/`split`，行序按文件；评估脚本按文件名对齐到 exp143 缓存。

用法：`.venv/bin/python tools/tuev_scatter_feat.py --out runs/<rid>/scatter.npz --workers 12`
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = '/home/argonaut/DataDisk/Event/TUEV/v2.0.1/edf'
FS = 200.0
WIN = 1000
FFT = 1024
SIGMAS = [2 ** j for j in range(6)]        # 1,2,4,8,16,32 采样
WC = 0.75                                  # 基小波中心频率（rad/sample）
LOWPASS = 20                               # 100 ms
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
DROP = ['PHOTIC-REF', 'IBI', 'BURSTS', 'SUPPR', 'EEG ROC-REF', 'EEG LOC-REF', 'EEG EKG1-REF',
        'EMG-REF', 'EEG C3P-REF', 'EEG C4P-REF', 'EEG SP1-REF', 'EEG SP2-REF', 'EEG LUC-REF',
        'EEG RLC-REF', 'EEG RESP1-REF', 'EEG RESP2-REF', 'EEG EKG-REF', 'RESP ABDOMEN-REF',
        'ECG EKG-REF', 'PULSE RATE', 'EEG PG2-REF', 'EEG PG1-REF']
DROP += [f'EEG {i}-REF' for i in range(20, 129)]


def wavelets(nfft: int = FFT) -> list[np.ndarray]:
    w = 2 * np.pi * np.fft.fftfreq(nfft)      # rad/sample
    return [np.exp(-0.5 * (sigma * (w - WC)) ** 2) for sigma in SIGMAS]


H = None


def _h():
    global H
    if H is None:
        H = wavelets()
    return H


def lowpass(u: np.ndarray) -> np.ndarray:
    k = np.ones(LOWPASS) / LOWPASS
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode='same'), -1, u)


def scatter_windows(w: np.ndarray) -> np.ndarray:
    """w: (n, ch, T) → (n, 368) 散射特征。"""
    n, ch, T = w.shape
    X = np.fft.rfft(w, n=FFT, axis=-1)
    Hl = _h()
    s1 = []
    for hj in Hl:
        U = np.abs(np.fft.irfft(X * hj[None, None, :FFT // 2 + 1], n=FFT, axis=-1))[:, :, :T]
        U = lowpass(U)
        lg = np.log(U + 1e-6)
        full_mean = lg.mean(-1)
        center = lg[:, :, T // 2 - 100:T // 2 + 100].mean(-1)
        full_std = lg.std(-1)
        s1.append(np.concatenate([full_mean, center, full_std], 1))
        s1[-1] = s1[-1].reshape(n, ch, 3)
    s1 = np.stack(s1, 1)                        # (n, 6, ch, 3)
    s2 = []
    # 二阶：对 |x*ψ_j| 再乘 ψ_{j+1}
    Us = []
    for hj in Hl:
        U = np.abs(np.fft.irfft(X * hj[None, None, :FFT // 2 + 1], n=FFT, axis=-1))[:, :, :T]
        Us.append(U)
    for j in range(len(SIGMAS) - 1):
        U = Us[j]
        Uf = np.fft.rfft(U, n=FFT, axis=-1)
        V = np.abs(np.fft.irfft(Uf * Hl[j + 1][None, None, :FFT // 2 + 1], n=FFT, axis=-1))[:, :, :T]
        s2.append(np.log(lowpass(V).mean(-1) + 1e-6))
    s2 = np.stack(s2, 1).reshape(n, -1)         # (n, 5*ch)
    return np.concatenate([s1.reshape(n, -1), s2], 1)


def process_one(args: tuple[str, str]):
    fname, split = args
    t0 = time.time()
    try:
        import mne
        raw = mne.io.read_raw_edf(fname, preload=True, verbose='ERROR')
        drop = [c for c in DROP if c in raw.ch_names]
        if drop:
            raw.drop_channels(drop)
        if set(STD23) - set(raw.ch_names):
            return {'file': fname, 'error': f'missing {sorted(set(STD23) - set(raw.ch_names))}',
                    'nwin': 0}, split
        raw.reorder_channels(STD23)
        raw.filter(l_freq=0.1, h_freq=75.0, verbose='ERROR')
        raw.notch_filter(50.0, verbose='ERROR')
        raw.resample(FS, verbose='ERROR')
        x = raw.get_data(units='uV').astype(np.float32)
        times = raw.times.astype(np.float64)
        raw.close()
        idx = {c: i for i, c in enumerate(STD23)}
        bp = np.stack([x[idx[a]] - x[idx[b]] for a, b in BIPOLAR])              # (16, T)
        rec = fname[:-3] + 'rec'
        ev = np.atleast_2d(np.genfromtxt(rec, delimiter=','))
        labels = ev[:, 3].astype(int)
        starts = np.searchsorted(times, ev[:, 1])
        ends = np.searchsorted(times, ev[:, 2])
        n = len(labels)
        off = bp.shape[1]
        tiled = np.concatenate([bp, bp, bp], axis=1)
        wins = np.empty((n, 16, WIN), dtype=np.float32)
        for i in range(n):
            s = off + int(starts[i]) - 2 * int(FS)
            e = off + int(ends[i]) + 2 * int(FS)
            seg = tiled[:, s:e]
            if seg.shape[1] != WIN:
                seg = seg[:, :WIN] if seg.shape[1] > WIN else np.pad(seg, ((0, 0), (0, WIN - seg.shape[1])))
            wins[i] = seg
        feat = scatter_windows(wins.astype(np.float64)).astype(np.float32)
        return {'file': fname, 'nwin': int(n), 'X': feat, 'y': labels,
                'split': split, 'sec': round(time.time() - t0, 1), 'error': None}, split
    except Exception as e:  # noqa: BLE001
        return {'file': fname, 'error': f'{type(e).__name__}: {e}', 'nwin': 0}, split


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
                files.append((str(f), split))
    # LaBraM split：只处理官方 train（=train+val），官方 eval 不读
    train_files = [f for f, s in files if s == 'train']
    prefixes = sorted({os.path.basename(f).split('_')[0] for f in train_files})
    rng = np.random.RandomState(4523)
    val_sub = set(rng.choice(prefixes, size=int(len(prefixes) * 0.2), replace=False).tolist())
    jobs = []
    for f, s in files:
        if s != 'train':
            continue
        sp = 'val' if os.path.basename(f).split('_')[0] in val_sub else 'train'
        jobs.append((f, sp))
    if args.limit:
        jobs = jobs[:args.limit]
    print(f'{len(jobs)} train/val edf (official eval NOT read)', flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs)):
            r, _ = fu.result()
            results.append(r)
            if r.get('error'):
                print('ERR', os.path.basename(r['file']), r['error'], flush=True)
            if (i + 1) % 40 == 0:
                print(f'{i+1}/{len(jobs)} done', flush=True)
    ok = [r for r in results if not r.get('error')]
    ok.sort(key=lambda r: r['file'])
    names = np.array([os.path.basename(r['file']) for r in ok])
    nwin = np.array([r['nwin'] for r in ok])
    X = np.concatenate([r['X'] for r in ok], 0)
    y = np.concatenate([r['y'] for r in ok], 0)
    split = np.array([r['split'] for r in ok])
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, file_names=names, nwin=nwin, X_scatter=X, y=y, split=split)
    print(f'wrote {out} X={X.shape} files={len(ok)} windows={int(nwin.sum())} '
          f'train/val={int((split=="train").sum())}/{int((split=="val").sum())} '
          f'elapsed={round(time.time()-t0,1)}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
