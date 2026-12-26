#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_biot_rewindow.py — TUEV 按 BIOT/LaBraM 的 5 s 协议重切（本地原始语料），只产特征缓存。

协议来源（2026-11-14 实测，见 notes/alignment-inventory-2026-11-14.md 与 R3 笔记）：
  - 数据：`/home/argonaut/DataDisk/Event/TUEV/v2.0.1/edf/{train,eval}`（518 EDF + 518 `.rec`）；
  - 通道：23 个标准单极（`EEG FP1-REF` … `EEG T2-REF`）→ **16 双极**（BIOT `convert_signals`）；
    丢 `PHOTIC/IBI/BURSTS/SUPP/ROC/LOC/EKG*/EMG/C3P/C4P/SP1/SP2/EEG 20-128`；
  - 预处理：0.1–75 Hz + 50 Hz notch → **200 Hz**（LaBraM `readEDF`）；
  - 窗：每个 `.rec` 事件取 `[start-2s, end+2s]`（事件时长全是 1.0 s → **5 s = 1000 采样**），
    边界用 3× 平铺处理（LaBraM/BIOT `BuildEvents`）；
  - split：**test = 官方 eval**；train/val = 官方 train 按文件名前缀 20% 分 val（LaBraM `seed=4523`；
    本脚本用 **sorted(prefixes)** 保证可复现，见笔记“与他们的差异”一节）；
  - 标签：`.rec` 第 4 列 1..6（spsw/gped/pled/eyem/artf/bckg）。

输出（npz）：X_bp80 / X_se16 / X_slope16 / X_tot16 / y / file_idx / split / prefixes / nwin。
不产模型、不读任何外部数字、不做选择。

用法：
    uv run --extra science python tools/tuev_biot_rewindow.py --out runs/<rid>/features_biot5s.npz --workers 12
    ... --limit 4   # 冒烟
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = '/home/argonaut/DataDisk/Event/TUEV/v2.0.1/edf'
FS_TARGET = 200.0
WIN = 1000                      # 5 s @200 Hz
BANDS = [('delta', 1.0, 4.0), ('theta', 4.0, 8.0), ('alpha', 8.0, 13.0),
         ('beta', 13.0, 30.0), ('gamma', 30.0, 45.0)]

DROP = ['PHOTIC-REF', 'IBI', 'BURSTS', 'SUPPR', 'EEG ROC-REF', 'EEG LOC-REF', 'EEG EKG1-REF',
        'EMG-REF', 'EEG C3P-REF', 'EEG C4P-REF', 'EEG SP1-REF', 'EEG SP2-REF', 'EEG LUC-REF',
        'EEG RLC-REF', 'EEG RESP1-REF', 'EEG RESP2-REF', 'EEG EKG-REF', 'RESP ABDOMEN-REF',
        'ECG EKG-REF', 'PULSE RATE', 'EEG PG2-REF', 'EEG PG1-REF']
DROP += [f'EEG {i}-REF' for i in range(20, 129)]
STD23 = ['EEG FP1-REF', 'EEG FP2-REF', 'EEG F3-REF', 'EEG F4-REF', 'EEG C3-REF', 'EEG C4-REF',
         'EEG P3-REF', 'EEG P4-REF', 'EEG O1-REF', 'EEG O2-REF', 'EEG F7-REF', 'EEG F8-REF',
         'EEG T3-REF', 'EEG T4-REF', 'EEG T5-REF', 'EEG T6-REF', 'EEG A1-REF', 'EEG A2-REF',
         'EEG FZ-REF', 'EEG CZ-REF', 'EEG PZ-REF', 'EEG T1-REF', 'EEG T2-REF']
# BIOT convert_signals 的 16 双极（顺序即其注释 0..7,14..21）
BIPOLAR = [('EEG FP1-REF', 'EEG F7-REF'), ('EEG F7-REF', 'EEG T3-REF'),
           ('EEG T3-REF', 'EEG T5-REF'), ('EEG T5-REF', 'EEG O1-REF'),
           ('EEG FP2-REF', 'EEG F8-REF'), ('EEG F8-REF', 'EEG T4-REF'),
           ('EEG T4-REF', 'EEG T6-REF'), ('EEG T6-REF', 'EEG O2-REF'),
           ('EEG FP1-REF', 'EEG F3-REF'), ('EEG F3-REF', 'EEG C3-REF'),
           ('EEG C3-REF', 'EEG P3-REF'), ('EEG P3-REF', 'EEG O1-REF'),
           ('EEG FP2-REF', 'EEG F4-REF'), ('EEG F4-REF', 'EEG C4-REF'),
           ('EEG C4-REF', 'EEG P4-REF'), ('EEG P4-REF', 'EEG O2-REF')]


def process_one(args):
    fname, split_hint, dump_dir = args
    t0 = time.time()
    try:
        import mne
        from scipy.signal import welch
        raw = mne.io.read_raw_edf(fname, preload=True, verbose='ERROR')
        drop = [c for c in DROP if c in raw.ch_names]
        if drop:
            raw.drop_channels(drop)
        if set(STD23) - set(raw.ch_names):
            return {'file': fname, 'error': f'missing {sorted(set(STD23) - set(raw.ch_names))}',
                    'nwin': 0}, split_hint
        raw.reorder_channels(STD23)
        raw.filter(l_freq=0.1, h_freq=75.0, verbose='ERROR')
        raw.notch_filter(50.0, verbose='ERROR')
        raw.resample(FS_TARGET, verbose='ERROR')
        x = raw.get_data(units='uV').astype(np.float32)   # (23, T)
        times = raw.times.astype(np.float64)
        raw.close()

        idx = {c: i for i, c in enumerate(STD23)}
        bp = np.stack([x[idx[a]] - x[idx[b]] for a, b in BIPOLAR])   # (16, T)
        rec = fname[:-3] + 'rec'
        ev = np.atleast_2d(np.genfromtxt(rec, delimiter=','))
        labels = ev[:, 3].astype(int)
        starts = np.searchsorted(times, ev[:, 1])
        ends = np.searchsorted(times, ev[:, 2])
        n = len(labels)
        if n == 0:
            return {'file': fname, 'error': 'no events', 'nwin': 0}, split_hint
        off = bp.shape[1]
        tiled = np.concatenate([bp, bp, bp], axis=1)
        wins = np.empty((n, 16, WIN), dtype=np.float32)
        for i in range(n):
            s = off + int(starts[i]) - 2 * int(FS_TARGET)
            e = off + int(ends[i]) + 2 * int(FS_TARGET)
            seg = tiled[:, s:e]
            if seg.shape[1] != WIN:
                seg = seg[:, :WIN] if seg.shape[1] > WIN else np.pad(seg, ((0, 0), (0, WIN - seg.shape[1])))
            wins[i] = seg

        f, pxx = welch(wins.astype(np.float64), fs=FS_TARGET, nperseg=int(FS_TARGET),
                       noverlap=int(FS_TARGET) // 2, axis=-1)      # (n,16,F)
        bp_feat = np.empty((n, 16, len(BANDS)), dtype=np.float32)
        for bi, (_, lo, hi) in enumerate(BANDS):
            m = (f >= lo) & (f < hi)
            bp_feat[:, :, bi] = pxx[:, :, m].sum(axis=-1)
        logbp = np.log10(np.maximum(bp_feat, 1e-20)).reshape(n, -1)     # 80
        total = np.log10(np.maximum(pxx.sum(axis=-1), 1e-20))            # (n,16)
        cum = np.cumsum(pxx, axis=-1)
        edge = np.empty((n, 16), dtype=np.float32)
        for ch in range(16):
            thr = 0.9 * cum[:, ch, -1]
            edge[:, ch] = f[np.argmax(cum[:, ch] >= thr[:, None], axis=1)]
        lf = np.log10(np.maximum(f, 1e-6))
        with np.errstate(invalid='ignore'):
            slope = np.polyfit(lf, np.log10(np.maximum(pxx, 1e-20)).transpose(0, 2, 1)
                               .reshape(-1, len(f)).T, 1)[0].reshape(n, 16)
        win_file = None
        if dump_dir:
            win_file = os.path.join(dump_dir, os.path.basename(fname)[:-4] + '.win.npy')
            np.save(win_file, wins.astype(np.float16))   # (n,16,1000) float16
        meta = {'file': os.path.basename(fname), 'prefix': os.path.basename(fname).split('_')[0],
                'nwin': int(n), 'split_hint': split_hint, 'sfreq_src': 250.0,
                'win_file': win_file,
                'sec': round(time.time() - t0, 1), 'error': None}
        return {'meta': meta,
                'X_bp80': logbp.astype(np.float32),
                'X_se16': edge.reshape(n, -1),
                'X_slope16': np.nan_to_num(slope).reshape(n, -1).astype(np.float32),
                'X_tot16': total.reshape(n, -1).astype(np.float32),
                'y': labels}, split_hint
    except Exception as e:  # noqa: BLE001
        return {'file': fname, 'error': f'{type(e).__name__}: {e}', 'nwin': 0}, split_hint


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=None, help='覆盖数据根目录（服务器上用）')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--dump-windows', default=None,
                    help='若给出目录：每文件另存 <stem>.win.npy（float16, (n,16,1000)）供 dl_embed 提特征')
    args = ap.parse_args(argv)
    t0 = time.time()

    global ROOT
    if args.root:
        ROOT = Path(args.root)
    files = []
    for split in ('train', 'eval'):
        for d in sorted(Path(ROOT, split).glob('*')):
            for f in sorted(d.glob('*.edf')):
                files.append((str(f), split))
    if args.limit:
        files = files[:args.limit]
    print(f'{len(files)} edf files', flush=True)

    # LaBraM split：test = 官方 eval；train/val = 官方 train 按前缀 20%（seed 4523，sorted）
    train_files = [f for f, s in files if s == 'train']
    prefixes = sorted({os.path.basename(f).split('_')[0] for f in train_files})
    rng = np.random.RandomState(4523)
    val_sub = set(rng.choice(prefixes, size=int(len(prefixes) * 0.2), replace=False).tolist())
    print(f'train prefixes {len(prefixes)}, val {len(val_sub)}', flush=True)

    def split_of(f, hint):
        if hint == 'eval':
            return 'test'
        return 'val' if os.path.basename(f).split('_')[0] in val_sub else 'train'

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        dump_dir = args.dump_windows
        if dump_dir:
            Path(dump_dir).mkdir(parents=True, exist_ok=True)
        futs = {ex.submit(process_one, (f, s, dump_dir)): (f, s) for f, s in files}
        results = []
        for k, fut in enumerate(as_completed(futs), 1):
            r, hint = fut.result()
            results.append((r, hint))
            if k % 25 == 0 or k == len(files):
                ok = sum(1 for r2, _ in results if r2.get('meta'))
                print(f'  {k}/{len(files)} done, ok={ok}, elapsed={time.time()-t0:.0f}s', flush=True)

    ok = [(r, h) for r, h in results if r.get('meta')]
    errs = [r for r, _ in results if not r.get('meta')]
    print(f'ok files {len(ok)}, errors {len(errs)}', flush=True)
    for e in errs[:10]:
        print('  ERR', e.get('file'), e.get('error'), flush=True)

    stems = ['X_bp80', 'X_se16', 'X_slope16', 'X_tot16', 'y']
    arrays = {s: np.concatenate([r[s] for r, _ in ok], axis=0) for s in stems}
    file_idx = np.concatenate([np.full(r['meta']['nwin'], i) for i, (r, _) in enumerate(ok)])
    splits = np.array([split_of(r['meta']['file'], h) for r, h in ok])
    prefixes_out = np.array([r['meta']['prefix'] for r, _ in ok])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    win_files = np.array([r['meta'].get('win_file') or '' for r, _ in ok])
    np.savez_compressed(args.out, **arrays, file_idx=file_idx, file_splits=splits,
                        file_prefixes=prefixes_out,
                        file_names=np.array([r['meta']['file'] for r, _ in ok]),
                        file_nwin=np.array([r['meta']['nwin'] for r, _ in ok]),
                        file_win_files=win_files)
    summary = {
        'n_files': len(ok), 'n_errors': len(errs), 'n_windows': int(len(arrays['y'])),
        'class_counts': {int(k): int(v) for k, v in zip(*np.unique(arrays['y'], return_counts=True))},
        'splits_by_file': {s: int((splits == s).sum()) for s in ('train', 'val', 'test')},
        'val_prefixes': sorted(val_sub),
        'windows_per_split': {s: int(sum(file_nwin_i for file_nwin_i, sp in
                                         zip([r['meta']['nwin'] for r, _ in ok], splits) if sp == s))
                              for s in ('train', 'val', 'test')},
        'errors': [{'file': e.get('file'), 'error': e.get('error')} for e in errs],
        'elapsed_s': round(time.time() - t0, 1),
    }
    Path(args.out).with_suffix('.summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main(sys.argv[1:])
