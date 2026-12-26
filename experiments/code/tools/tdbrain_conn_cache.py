#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_conn_cache.py — TDBrain restEC 的**连通性/APF/相对功率**特征缓存（1036 例）。

目的：给 MDD 特异表示（长期计划 (3)）准备不依赖协方差切空间的表示：
- `logpsd`：(26 导 × 89 频点, 1–45 Hz @0.5 Hz) log 功率谱；
- `apf` / `apf_prom`：每导 alpha 峰频（7.5–12.5 Hz 内 PSD 最大处）与峰突出度（峰/带内中位）；
- `wpli`：(5 频带 × 26 × 26) 加权相位滞后指数（Hilbert 解析信号的 |mean Im| / mean |Im|）；
- `relbp`：(26 × 5) 相对频带功率。

**不做微状态**（聚类需要自定义 pipeline + 大量时间；本轮在笔记里说明为何暂缓）。

病例顺序与 `runs/exp116-tdbrain-official-20261113/features.npz` 的 `ids` 完全一致，
方便直接拼接；只读 restEC（与既往全部 TDBrain 实验一致）。

用法：
    uv run --extra science python tools/tdbrain_conn_cache.py \
        --ref runs/exp116-tdbrain-official-20261113/features.npz \
        --out runs/exp137-tdbrain-conn-20261113/conn.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import mne
from scipy.signal import butter, decimate, hilbert, sosfiltfilt, welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.tdbrain_riemann import CH  # noqa: E402

BASE = Path('/home/argonaut/DataDisk/TDBRAIN_Dataset_V3_1_Encr/TDBRAIN_Dataset_V3_1')
FS = 500.0
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30), 'gamma': (30, 45)}
APF_RANGE = (7.5, 12.5)
DEC = 4                     # 500 → 125 Hz（相位关系用）


def subject_feats(path: Path):
    raw = mne.io.read_raw_bdf(str(path), preload=True, verbose='ERROR')
    names = raw.ch_names
    idx = [names.index(c) for c in CH if c in names]
    assert len(idx) == len(CH), (path, len(idx))
    x = raw.get_data()[idx].astype(np.float64)
    x -= x.mean(axis=1, keepdims=True)

    # 1) PSD（1–45 Hz，0.5 Hz 分辨率）
    f, p = welch(x, fs=FS, nperseg=1000, noverlap=500, axis=-1)
    m = (f >= 1.0) & (f <= 45.0)
    logpsd = np.log10(np.maximum(p[:, m], 1e-20)).astype(np.float32)
    fr = f[m]

    # 2) APF：7.5–12.5 Hz 内的峰
    am = (fr >= APF_RANGE[0]) & (fr <= APF_RANGE[1])
    pb = p[:, (f >= APF_RANGE[0]) & (f <= APF_RANGE[1])]
    apf = fr[am][pb.argmax(axis=1)].astype(np.float32)
    prom = (pb.max(axis=1) / (np.median(pb, axis=1) + 1e-30)).astype(np.float32)

    # 3) 相对频带功率
    relbp = np.empty((len(idx), len(BANDS)), dtype=np.float32)
    tot = p[:, (f >= 1) & (f <= 45)].sum(axis=1)
    for b, (lo, hi) in enumerate(BANDS.values()):
        relbp[:, b] = (p[:, (f >= lo) & (f < hi)].sum(axis=1) / (tot + 1e-30)).astype(np.float32)

    # 4) wPLI（每频带 analytic signal → |mean Im|/mean|Im|）
    n = len(idx)
    wpli = np.zeros((len(BANDS), n, n), dtype=np.float32)
    for b, (lo, hi) in enumerate(BANDS.values()):
        sos = butter(4, [lo, hi], btype='bandpass', fs=FS, output='sos')
        xb = sosfiltfilt(sos, x, axis=1)
        xd = decimate(xb, DEC, axis=1, ftype='fir', zero_phase=True)
        z = hilbert(xd, axis=1)
        re, im = z.real, z.imag
        # Im(z_i conj z_j) = im_i*re_j - re_i*im_j
        num = (im @ re.T - re @ im.T) / xd.shape[1]
        prod = np.abs(im[:, None, :] * re[None, :, :] - re[:, None, :] * im[None, :, :])  # (n,n,T)
        den = prod.mean(axis=-1)
        wpli[b] = np.abs(num) / (den + 1e-30)
        del prod
    return logpsd, apf, prom, wpli, relbp


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args(argv)
    t0 = time.time()

    ref = np.load(args.ref, allow_pickle=True)
    ids = [str(x) for x in ref['ids']]
    if args.limit:
        ids = ids[:args.limit]
    logpsd, apf, prom, wpli, relbp = [], [], [], [], []
    miss = []
    for k, sid in enumerate(ids):
        fs = list((BASE / sid / 'ses-1' / 'eeg').glob('*_task-restEC_eeg.bdf'))
        if not fs:
            miss.append(sid)
            print(f'[{k + 1}/{len(ids)}] MISSING {sid}', flush=True)
            continue
        a, b, c, d, e = subject_feats(fs[0])
        logpsd.append(a); apf.append(b); prom.append(c); wpli.append(d); relbp.append(e)
        if (k + 1) % 25 == 0:
            print(f'[{k + 1}/{len(ids)}] {sid} elapsed {time.time() - t0:.0f}s', flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=np.array([i for i in ids if i not in set(miss)]),
                        logpsd=np.asarray(logpsd, dtype=np.float32),
                        apf=np.asarray(apf, dtype=np.float32),
                        apf_prom=np.asarray(prom, dtype=np.float32),
                        wpli=np.asarray(wpli, dtype=np.float32),
                        relbp=np.asarray(relbp, dtype=np.float32))
    print('wrote', out, 'n', len(logpsd), 'missing', len(miss), 'in', round(time.time() - t0, 1), 's', flush=True)
    Path(str(out) + '.json').write_text(json.dumps(
        {'schema': 'tdbrain_conn_cache/v1', 'n': len(logpsd), 'missing': miss,
         'bands': list(BANDS), 'decimate': DEC, 'apf_range': APF_RANGE,
         'runtime_s': round(time.time() - t0, 1)}, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
