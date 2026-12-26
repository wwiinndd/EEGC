#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_test_shift_audit.py — BCIC-IV-2a **test 侧无标签位移审计**（预注册见
notes/weak-datasets-test-shift-audit-prereg-2026-11-14.md §1A）。

只读 A08–A09 的**特征**，**不读 labels.npy 的 test 行**；不训练/不选择任何模型。
输出：源(A01–A05) vs 目标(A08/A09) 的域判别器 ε、代理 A-distance、源内留一被试基线、
以及「源 CSP 固定滤波器在目标上的 logvar 分布偏移」。

用法：`.venv/bin/python tools/bcic2a_test_shift_audit.py --out runs/<rid>/audit.json`
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pipelines'))
from tools.bcic2a_csbrain_protocol import DROP, BANDS, preprocess  # noqa: E402
from tools.shift_audit_utils import proxy_epsilon, quantiles  # noqa: E402

BASE = Path('/home/argonaut/DataDisk/Action/BNCI2014_001')
FS = 200.0
TRAIN_S = ['1', '2', '3', '4', '5']
TEST_S = ['8', '9']


def load_x_only():
    """只读 X.npy + meta.csv；**不打开 labels.npy**。"""
    X = np.load(BASE / 'X.npy').astype(np.float64)
    rows = list(csv.DictReader(open(BASE / 'meta.csv', encoding='utf-8')))
    subj = np.array([r['subject'] for r in rows])
    sess = np.array([r['session'] for r in rows])
    run = np.array([r['run'] for r in rows])
    keep = np.array([(s, ss, rr) not in DROP for s, ss, rr in zip(subj, sess, run)])
    use = keep & np.isin(subj, TRAIN_S + TEST_S)
    return X[use], subj[use]


def bp110(x: np.ndarray) -> np.ndarray:
    f, pxx = welch(x, fs=FS, nperseg=200, noverlap=100, axis=-1)
    out = np.empty((x.shape[0], len(BANDS), x.shape[1]))
    for b, (_, lo, hi) in enumerate(BANDS):
        m = (f >= lo) & (f < hi)
        out[:, b, :] = pxx[:, :, m].sum(axis=-1)
    return np.log10(np.maximum(out, 1e-20)).transpose(0, 2, 1).reshape(x.shape[0], -1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    X, subj = load_x_only()
    assert set(np.unique(subj)) <= set(TRAIN_S + TEST_S), np.unique(subj)
    print('loaded', X.shape, 'subjects', sorted(set(subj.tolist())), flush=True)
    Xp = preprocess(X)
    F = bp110(Xp)
    src = np.isin(subj, TRAIN_S)
    out = {'schema': 'test_shift_audit/v1',
           'dataset': 'BCIC-IV-2a',
           'scope': 'A08-A09 test features only; labels for test rows NOT read; no model selection',
           'feature': '110 log bandpower (5 bands x 22 ch), CSBrain prep',
           'disclosure': 'test set A08-A09 previously read 2x (exp132 old protocol, exp176 CSBrain protocol)'}
    Fs = F[src]
    # 源内基线：留一被试（A01-A05）
    internal = {}
    for s in TRAIN_S:
        te = subj == s
        internal[s] = proxy_epsilon(F[src & ~te], F[te])
    out['internal_leave_one_subject_out'] = internal
    out['internal_mean_eps'] = float(np.mean([v['eps'] for v in internal.values()]))
    # 目标
    tgt = {}
    for s in TEST_S:
        tgt[s] = proxy_epsilon(Fs, F[subj == s])
    out['target_per_subject'] = tgt
    out['target_pooled'] = proxy_epsilon(Fs, F[np.isin(subj, TEST_S)])
    out['eps_ratio_test_over_internal'] = (out['target_pooled']['eps'] /
                                           out['internal_mean_eps'])
    # 源 CSP 固定滤波器在目标上的 logvar 分布偏移（无标签：CSP 只用源拟合；
    # 源码里只按源行索引读 labels，test 行的标签从不读取）
    from pipelines.primitives import bandpass_epochs, csp_fit, csp_transform
    DSC = ['feet', 'left_hand', 'right_hand', 'tongue']
    lab_mm = np.load(BASE / 'labels.npy', mmap_mode='r')
    src_idx = np.where(src)[0]
    # 需要把 X 的行索引映射回原始 5184 行：load_x_only 用了 keep 掩码，这里重算同一掩码
    rows = list(csv.DictReader(open(BASE / 'meta.csv', encoding='utf-8')))
    subj_all = np.array([r['subject'] for r in rows])
    sess = np.array([r['session'] for r in rows]); run = np.array([r['run'] for r in rows])
    keep = np.array([(s, ss, rr) not in DROP for s, ss, rr in zip(subj_all, sess, run)])
    orows = np.where(keep & np.isin(subj_all, TRAIN_S + TEST_S))[0]
    ys_src = np.array([DSC.index(str(lab_mm[i])) for i in orows[src_idx]])
    band = bandpass_epochs(Xp, FS, (8.0, 30.0)).astype(np.float32)
    shifts = {}
    # 内部基线：源内留一被试，用其余 4 人拟合 CSP，量同一 z 位移
    internal_shift = {}
    src_rows = np.where(src)[0]
    for c in range(4):
        W = csp_fit(band[src], (ys_src == c).astype(int), n_components=2)
        base_feat = csp_transform(band[src], W)
        a = base_feat.mean(0)
        sd = base_feat.std(0) + 1e-9
        for s in TEST_S:
            b = csp_transform(band[subj == s], W).mean(0)
            shifts[f'{DSC[c]}|A0{s}'] = float(np.linalg.norm((b - a) / sd))
        for s in TRAIN_S:
            keep_s = (subj != s)[src_rows]
            W_in = csp_fit(band[src][keep_s], (ys_src[keep_s] == c).astype(int), n_components=2)
            base_in = csp_transform(band[src][keep_s], W_in)
            a_in, sd_in = base_in.mean(0), base_in.std(0) + 1e-9
            b_in = csp_transform(band[subj == s], W_in).mean(0)
            internal_shift[f'{DSC[c]}|A0{s}'] = float(np.linalg.norm((b_in - a_in) / sd_in))
    out['source_csp_logvar_shift_z'] = shifts
    out['source_csp_logvar_shift_z_mean'] = float(np.mean(list(shifts.values())))
    out['internal_csp_logvar_shift_z'] = internal_shift
    out['internal_csp_logvar_shift_z_mean'] = float(np.mean(list(internal_shift.values())))
    out['shift_ratio_test_over_internal'] = (out['source_csp_logvar_shift_z_mean'] /
                                             out['internal_csp_logvar_shift_z_mean'])
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'internal_mean_eps': out['internal_mean_eps'],
                      'target_pooled': out['target_pooled'],
                      'per_subject': tgt,
                      'csp_shift_z_mean': out['source_csp_logvar_shift_z_mean']},
                     indent=1), flush=True)
    print('wrote', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
