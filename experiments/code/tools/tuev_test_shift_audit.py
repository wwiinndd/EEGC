#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_test_shift_audit.py — TUEV **test 侧无标签位移审计**（预注册见
notes/weak-datasets-test-shift-audit-prereg-2026-11-14.md §1B）。

只读官方 eval 的**特征**（morph2 166 维），不读 `y`；不训练/不选择模型。
输出：源(官方 train) vs 目标(官方 eval) 的域判别器 ε、代理 A-distance；源内前缀对半基线；
以及「每个目标文件被判为 target 的比例」分布（位移是否集中在少数文件）。

用法：`.venv/bin/python tools/tuev_test_shift_audit.py --out runs/<rid>/audit.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.shift_audit_utils import logreg, proxy_epsilon, quantiles  # noqa: E402

BASE = 'runs/exp143-tuev-biot-rewindow-20261114/features_biot5s.npz'
MORPH2 = 'runs/exp163-tuev-morph2-20261114/morph2.npz'


def align(npz_path: str, key: str, base) -> np.ndarray:
    m = np.load(npz_path)
    names = [str(x) for x in m['file_names']]
    nwin = dict(zip(names, m['nwin']))
    off, m_off = 0, {}
    for name in names:
        m_off[name] = off
        off += int(nwin[name])
    b_names = [str(x) for x in base['file_names']]
    fidx = base['file_idx'].astype(int)
    X = np.zeros((len(fidx), m[key].shape[1]), dtype=np.float32)
    for i, name in enumerate(b_names):
        rows = np.where(fidx == i)[0]
        assert int(nwin[name]) == len(rows)
        s = m_off[name]
        X[rows] = m[key][s:s + len(rows)]
    return X


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    b = np.load(BASE)
    fidx = b['file_idx'].astype(int)
    fsplits = np.array([str(s) for s in b['file_splits']])
    pref = np.array([str(p) for p in b['file_prefixes']])
    names = [str(x) for x in b['file_names']]
    ws = fsplits[fidx]
    X = align(MORPH2, 'X_morph2', b)
    tr, te = ws == 'train', ws == 'test'
    print(f'train {tr.sum()} test {te.sum()} (labels never read)', flush=True)
    out = {'schema': 'test_shift_audit/v1', 'dataset': 'TUEV',
           'scope': 'official eval features only (morph2); y never read; no model selection',
           'disclosure': 'TUEV eval previously read >=4x (old 2 s protocol >=3; exp173 5 s protocol 1)',
           'n_train_windows': int(tr.sum()), 'n_test_windows': int(te.sum())}
    out['train_vs_test'] = proxy_epsilon(X[tr], X[te])
    # 源内基线：train 前缀对半（seed 0）
    prefixes = np.array(sorted(set(pref[fidx][tr].tolist())))
    rng = np.random.default_rng(0)
    half = set(rng.choice(prefixes, size=len(prefixes) // 2, replace=False).tolist())
    is_half = np.isin(pref[fidx], list(half))
    A, B = X[tr & ~is_half], X[tr & is_half]
    out['internal_prefix_half_split'] = proxy_epsilon(A, B)
    # 每文件被判 target 的比例：用全部 train vs test 训练的判别器（无标签）
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
    Z = (X - mu) / sd
    Zp = np.vstack([Z[tr], Z[te]])
    zp = np.r_[np.zeros(int(tr.sum()), int), np.ones(int(te.sum()), int)]
    m = logreg(0.5).fit(Zp, zp)
    p = m.predict_proba(Zp)[:, 1]
    pfull = np.full(len(fidx), np.nan)          # 行空间 = 全部窗（train+val+test）
    pfull[tr] = p[:int(tr.sum())]
    pfull[te] = p[int(tr.sum()):]
    va = ws == 'val'                            # val 行不在判别器训练里，但也要有分数（仅用于文件级汇总）
    pfull[va] = m.predict_proba((X[va] - mu) / sd)[:, 1]
    assert not np.isnan(pfull).any()
    per_file, train_file = {}, {}
    for i, nm in enumerate(names):
        rows = fidx == i
        if int(rows.sum()) == 0:
            continue
        v = float(pfull[rows].mean())
        if ws[np.where(rows)[0][0]] == 'test':
            per_file[nm] = v
        else:
            train_file[nm] = v
    out['per_test_file_target_prob'] = per_file
    out['per_test_file_target_prob_quantiles'] = quantiles(list(per_file.values()))
    out['train_file_target_prob_quantiles'] = quantiles(list(train_file.values()))
    out['test_file_fraction_above_0.5'] = float(np.mean(np.array(list(per_file.values())) > 0.5))
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: out[k] for k in ('train_vs_test', 'internal_prefix_half_split',
                                          'per_test_file_target_prob_quantiles',
                                          'test_file_fraction_above_0.5')}, indent=1), flush=True)
    print('wrote', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
