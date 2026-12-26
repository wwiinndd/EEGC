#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_feat_cache.py — HMC 特征缓存（一次性），避免每轮重读 151 个整夜 EDF。

每 30 s epoch 存：4 EEG × 5 频带 log 功率（20）+ 4 EEG log 总功率（4）
+ EMG log var / log 高频功率（2）+ EOG log var / log 慢波功率（2）= 28 维，
外加 y、被试代码、被试内 epoch 序号（用于上下文/ordinal）。

协议：151 被试；固定 70/30 被试划分沿用 hmc_test_context.py（排序后前 70%）。
本缓存只含特征/标签，不含 test 选择逻辑。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import edfio
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.hmc_rf import BASE, FS, SEG, BANDS, EEG, CLS, scoring  # noqa: E402

FS = float(FS); SEG = int(SEG)


def one(sub):
    edf = BASE / f'{sub}.edf'; sc = BASE / f'{sub}_sleepscoring.txt'
    rows = scoring(sc)
    e = edfio.read_edf(str(edf)); labels = [s.label for s in e.signals]
    idx = [labels.index(c) for c in EEG if c in labels]
    if len(idx) < 4:
        return None
    data = np.stack([e.signals[i].data for i in idx]).astype(np.float64)
    emg = e.signals[labels.index('EMG chin')].data.astype(np.float64) if 'EMG chin' in labels else np.zeros(data.shape[1])
    eog = e.signals[labels.index('EOG E1-M2')].data.astype(np.float64) if 'EOG E1-M2' in labels else np.zeros(data.shape[1])
    feats, ys, eps = [], [], []
    for onset, y in rows:
        a = int(onset * FS); b = a + SEG * int(FS)
        if b > data.shape[1] or a < 0:
            continue
        x = data[:, a:b]
        f, psd = welch(x, fs=FS, nperseg=256, noverlap=128, axis=-1)
        bp = np.stack([np.log10(psd[:, (f >= lo) & (f < hi)].mean(axis=-1) + 1e-12) for lo, hi in BANDS.values()])  # (5,4)
        tot = np.log10(np.var(x, axis=1) + 1e-12)  # (4,)
        fe, pe = welch(emg[a:b], fs=FS, nperseg=256, noverlap=128)
        hf = np.log10(pe[(fe >= 15) & (fe < 30)].mean() + 1e-12)
        fo, po = welch(eog[a:b], fs=FS, nperseg=1024, noverlap=512)
        slow = np.log10(po[(fo >= 0.1) & (fo < 1.0)].mean() + 1e-12)
        feats.append(np.concatenate([bp.reshape(-1), tot, [np.log10(np.var(emg[a:b]) + 1e-12), hf,
                                                            np.log10(np.var(eog[a:b]) + 1e-12), slow]]))
        ys.append(y); eps.append(int(round(onset / SEG)))
    if not ys:
        return None
    return np.asarray(feats), np.asarray(ys), np.asarray(eps)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); args = ap.parse_args(argv)
    subs = sorted({p.name[:-4] for p in BASE.glob('*.edf') if not p.name.endswith('_sleepscoring.edf')})
    X, Y, S, E = [], [], [], []
    ok = []
    for i, s in enumerate(subs):
        r = one(s)
        if r is None:
            print('skip', s, flush=True); continue
        f, y, ep = r
        X.append(f); Y.append(y); E.append(ep); S.append(np.full(len(y), i)); ok.append(s)
        if (i + 1) % 20 == 0:
            print('read', i + 1, 'epochs', sum(len(v) for v in Y), flush=True)
    X = np.concatenate(X); Y = np.concatenate(Y); S = np.concatenate(S); E = np.concatenate(E)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'hmc_features.npz', X=X.astype(np.float32), y=Y.astype(np.int64),
                        subj=S.astype(np.int64), epoch=E.astype(np.int64), subjects=np.array(ok))
    # 固定 70/30 被试划分（与 hmc_test_context.py 一致：排序后前 70%）
    k = max(1, int(round(len(ok) * .7)))
    meta = {'schema': 'hmc_feat_cache/v1', 'subjects': len(ok), 'epochs': int(len(Y)),
            'class_counts': np.bincount(Y, minlength=5).tolist(),
            'split_note': 'sorted subject list; first 70% train (same as hmc_test_context.py)',
            'train_subjects': ok[:k], 'test_subjects': ok[k:],
            'feature_note': '4EEGx5band + 4EEG logvar + EMG logvar/HF + EOG logvar/slow'}
    (out / 'hmc_features.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k2: meta[k2] for k2 in ('subjects', 'epochs', 'class_counts')}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
