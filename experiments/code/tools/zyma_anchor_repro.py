#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_anchor_repro.py — Zyma dev 锚点 **.7639 的聚焦复现**（只跑预注册选中的配置）。

背景：`zyma_optimize.py` 的 25 组网格在复现时把最后一个 `tan5_both+brel_lda` 配置卡在
scipy lsqr（>30 min，见 `notes/weak-datasets-anchor-repro-2026-11-14.md` §4），因此改为：
- 复用 `tools/zyma_optimize.py` 的 `load_features / loso / val_report`（同一实现、同一缓存）；
- **只跑** exp149 预注册选出的配置 `tan5_both+brel + logreg(C=3)`，复现 train LOSO 窗级 .7639；
- 不重新选择、不新增候选、不读 test。

用法：`.venv/bin/python tools/zyma_anchor_repro.py --out runs/<rid> --cache <npz>`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.zyma_optimize import load_features, loso, val_report  # noqa: E402

COLS = ['tan5_4s', 'tan5_2s', 'bp_rel']     # = 组合 'tan5_both+brel'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    cache = Path(args.cache)
    sha = hashlib.sha256(cache.read_bytes()).hexdigest()[:16]
    per, _ = load_features(cache, recompute=False)
    print(f'cache {cache} sha256[:16]={sha} files={len(per)}', flush=True)
    res = {
        'schema': 'zyma_anchor_repro/v1',
        'protocol': 'NeuroLM Zyma: last 60 s, 0.1-75+notch50 -> 200 Hz, 4 s+2 s windows hop 2 s, 19 ch',
        'scope': 'subjects 00-30 (train 00-25 LOSO + val 26-30 reported); test 31-35 NOT loaded',
        'cache': str(cache), 'cache_sha256_16': sha,
        'config': 'tan5_both+brel + logreg(C=3, balanced)',
        'frozen_from': 'runs/exp149-zyma-dev-optimize-20261114 (selected in train-LOSO, v1.3)',
    }
    res['train_loso'] = loso(per, COLS, 'logreg', 3.0)
    print('train LOSO', res['train_loso'], flush=True)
    res['val'] = val_report(per, COLS, 'logreg', 3.0)
    print('val', res['val'], flush=True)
    res['elapsed_s'] = round(time.time() - t0, 1)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'zyma_anchor.json').write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                          encoding='utf-8')
    print('wrote', out / 'zyma_anchor.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
