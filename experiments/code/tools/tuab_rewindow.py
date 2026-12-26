#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuab_rewindow.py — TUAB 按「16 双极 / 10 s / 200 Hz」协议重切（只产特征缓存）。

协议来源（2026-11-14 核对，见预注册 §5）：
  - 数据：本地 `DataDisk/Abnormal/TUAB/edf/{train,eval}/{normal,abnormal}/01_tcp_ar`；
  - 丢非脑电：ROC/LOC/EKG1/EMG/PHOTIC/IBI/BURSTS/SUPPR/EEG 20-128 等（与 LaBraM/BIOT drop list 一致）；
  - 23 个标准单极 → **16 双极**（FP1-F7 … P4-O2，BIOT `convert_signals`）；
  - 0.1–75 Hz + 50 Hz notch → **200 Hz**（LaBraM `readEDF`）；
  - 窗：**10 s（2,000 采样）不重叠**，整段按窗铺满（尾部不足一窗丢弃）；标签 = recording 级；
  - split：test=官方 eval；train/val=官方 train 患者 80/20（**seed 20261115**，sorted 前缀）。

输出 npz：X_bp80 / X_se16 / X_slope16 / X_tot16 / y / file_idx / file_names / file_patients /
file_labels / file_split / file_nwin。
**本脚本不训练、不评估**——test 窗只建缓存，不参与任何 fit。

用法：
    uv run --extra science python tools/tuab_rewindow.py --out runs/<rid>/features_tuab.npz --workers 12
    ... --limit 4   # 冒烟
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
FS_TARGET = 200.0
WIN = 2000
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]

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


def process_one(args):
    fname, dump_dir = args
    t0 = time.time()
    try:
        import mne
        from fractions import Fraction
        from scipy.signal import butter, iirnotch, resample_poly, sosfiltfilt, tf2sos, welch
        raw = mne.io.read_raw_edf(fname, preload=True, verbose='ERROR')
        drop = [c for c in DROP if c in raw.ch_names]
        if drop:
            raw.drop_channels(drop)
        missing = set(STD23) - set(raw.ch_names)
        if missing:
            return {'file': fname, 'error': f'missing {sorted(missing)}', 'nwin': 0}
        raw.reorder_channels(STD23)
        fs_src = float(raw.info['sfreq'])
        x = raw.get_data(units='uV').astype(np.float32)
        raw.close()
        # scipy 版（比 mne filter/resample 快）：0.1–75 带通 + 50 Hz notch + 有理重采样到 200 Hz
        sos = butter(4, [0.1, 75.0], btype='bandpass', fs=fs_src, output='sos')
        x = sosfiltfilt(sos, x, axis=1).astype(np.float32)
        b, a = iirnotch(50.0, 30.0, fs=fs_src)
        x = sosfiltfilt(tf2sos(b, a), x, axis=1).astype(np.float32)
        if abs(fs_src - FS_TARGET) > 1e-6:
            frac = Fraction(FS_TARGET / fs_src).limit_denominator(1000)
            x = resample_poly(x, frac.numerator, frac.denominator, axis=1).astype(np.float32)
        idx = {c: i for i, c in enumerate(STD23)}
        bp = np.stack([x[idx[a]] - x[idx[b]] for a, b in BIPOLAR])   # (16, T)
        n = bp.shape[1] // WIN
        if n == 0:
            return {'file': fname, 'error': 'too short', 'nwin': 0}
        wins = np.stack([bp[:, i * WIN:(i + 1) * WIN] for i in range(n)])   # (n,16,2000)
        f, pxx = welch(wins.astype(np.float64), fs=FS_TARGET, nperseg=int(FS_TARGET),
                       noverlap=int(FS_TARGET) // 2, axis=-1)
        feats = np.empty((n, 16, len(BANDS)), dtype=np.float32)
        for bi, (lo, hi) in enumerate(BANDS):
            m = (f >= lo) & (f < hi)
            feats[:, :, bi] = pxx[:, :, m].sum(axis=-1)
        logbp = np.log10(np.maximum(feats, 1e-20)).reshape(n, -1)
        total = np.log10(np.maximum(pxx.sum(axis=-1), 1e-20))
        cum = np.cumsum(pxx, axis=-1)
        edge = np.empty((n, 16), dtype=np.float32)
        for ch in range(16):
            thr = 0.9 * cum[:, ch, -1]
            edge[:, ch] = f[np.argmax(cum[:, ch] >= thr[:, None], axis=1)]
        lf = np.log10(np.maximum(f, 1e-6))
        lp = np.log10(np.maximum(pxx, 1e-20)).transpose(0, 2, 1).reshape(-1, len(f))
        slope = np.polyfit(lf, lp.T, 1)[0].reshape(n, 16)
        win_file = None
        if dump_dir:
            win_file = os.path.join(dump_dir, os.path.basename(fname)[:-4] + '.win.npy')
            np.save(win_file, wins.astype(np.float16))     # (n,16,2000) float16
        return {'X_bp80': logbp, 'X_se16': edge, 'X_slope16': np.nan_to_num(slope).astype(np.float32),
                'X_tot16': total.reshape(n, 16), 'nwin': int(n), 'win_file': win_file,
                'sec': round(time.time() - t0, 1), 'error': None}
    except Exception as e:  # noqa: BLE001
        return {'file': fname, 'error': f'{type(e).__name__}: {e}', 'nwin': 0}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=None, help='覆盖数据根目录（服务器上用）')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--dump-windows', default=None,
                    help='若给出目录：每文件另存 <stem>.win.npy（float16, (n,16,2000)）供 dl_embed 提特征')
    args = ap.parse_args(argv)
    t0 = time.time()

    global ROOT
    if args.root:
        ROOT = Path(args.root)
    files = []
    for split in ('train', 'eval'):
        for label in ('normal', 'abnormal'):
            for p in sorted((ROOT / split / label / '01_tcp_ar').glob('*.edf')):
                files.append((str(p), 0 if label == 'normal' else 1, split))
    if args.limit:
        files = files[:args.limit]
    print(f'{len(files)} edf files', flush=True)

    # train/val：官方 train 患者 80/20（seed 20261115，sorted）
    train_pat = sorted({os.path.basename(f).split('_')[0] for f, _, s in files if s == 'train'})
    rng = np.random.RandomState(20261115)
    val_pat = set(rng.choice(train_pat, size=int(len(train_pat) * 0.2), replace=False).tolist())
    print(f'train patients {len(train_pat)}, val {len(val_pat)}', flush=True)

    def split_of(f, s):
        if s == 'eval':
            return 'test'
        return 'val' if os.path.basename(f).split('_')[0] in val_pat else 'train'

    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        dump_dir = args.dump_windows
        if dump_dir:
            Path(dump_dir).mkdir(parents=True, exist_ok=True)
        futs = {ex.submit(process_one, (f, dump_dir)): (f, lab, sp) for f, lab, sp in files}
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            f, lab, sp = futs[fut]
            results.append((r, f, lab, sp))
            if k % 100 == 0 or k == len(files):
                ok = sum(1 for r2, *_ in results if r2.get('X_bp80') is not None)
                print(f'  {k}/{len(files)} done, ok={ok}, {time.time()-t0:.0f}s', flush=True)

    ok = [(r, f, lab, sp) for r, f, lab, sp in results if r.get('X_bp80') is not None]
    errs = [(r, f) for r, f, _, _ in results if r.get('X_bp80') is None]
    print(f'ok {len(ok)} errors {len(errs)}', flush=True)
    for r, f in errs[:10]:
        print('  ERR', os.path.basename(f), r.get('error'), flush=True)

    stems = ['X_bp80', 'X_se16', 'X_slope16', 'X_tot16']
    arrays = {s: np.concatenate([r[s] for r, *_ in ok], axis=0) for s in stems}
    nwin = np.array([r['nwin'] for r, *_ in ok], dtype=int)
    y = np.concatenate([np.full(r['nwin'], lab) for r, _, lab, _ in ok]).astype(np.int8)
    file_idx = np.concatenate([np.full(r['nwin'], i) for i, (r, *_) in enumerate(ok)])
    names = np.array([os.path.basename(f) for _, f, _, _ in ok])
    pats = np.array([os.path.basename(f).split('_')[0] for _, f, _, _ in ok])
    layout = np.array([('abnormal' if lab == 1 else 'normal') for _, _, lab, _ in ok])
    sp = np.array([split_of(f, s) for _, f, _, s in ok])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    win_files = np.array([r.get('win_file') or '' for r, *_ in ok])
    np.savez_compressed(args.out, **arrays, y=y, file_idx=file_idx,
                        file_names=names, file_patients=pats, file_labels=layout,
                        file_split=sp, file_nwin=nwin, file_win_files=win_files)
    summary = {
        'n_files_ok': len(ok), 'n_errors': len(errs), 'n_windows': int(len(y)),
        'split_by_file': {s: int((sp == s).sum()) for s in ('train', 'val', 'test')},
        'split_by_windows': {s: int(y[(np.isin(file_idx, np.where(sp == s)[0]))].size)
                             for s in ('train', 'val', 'test')},
        'class_by_file': {s: {c: int(((sp == s) & (layout == c)).sum()) for c in ('normal', 'abnormal')}
                          for s in ('train', 'val', 'test')},
        'class_by_window': {c: int((y[0:] == (1 if c == 'abnormal' else 0)).sum())
                            for c in ('normal', 'abnormal')},
        'val_patients': len(val_pat),
        'errors': [{'file': os.path.basename(f), 'error': r.get('error')} for r, f in errs],
        'elapsed_s': round(time.time() - t0, 1),
    }
    Path(args.out).with_suffix('.summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
