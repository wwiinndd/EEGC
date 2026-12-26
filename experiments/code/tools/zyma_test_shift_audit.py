#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_test_shift_audit.py — Zyma **test 侧无标签位移审计**（预注册见
notes/weak-datasets-test-shift-audit-prereg-2026-11-14.md §1C）。

只读 `runs/exp172-.../features_test.npz` 的**特征**（不重读 EDF、不读 test 标签）；
不训练/不选择模型。输出：源(00–25) vs 目标(31–35) 的域判别器 ε、代理 A-distance；
源内留一被试 ε 分布；目标逐被试 ε；切空间几何距离比。

用法：`.venv/bin/python tools/zyma_test_shift_audit.py --out runs/<rid>/audit.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.shift_audit_utils import proxy_epsilon, quantiles  # noqa: E402

TRAIN_CACHE = Path('runs/exp149-zyma-dev-optimize-20261114/features_multiscale.npz')
TEST_CACHE = Path('runs/exp172-zyma-test-oneshot-20261114/features_test.npz')
NW = 29
TRAIN = list(range(0, 26))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    d = np.load(TRAIN_CACHE)
    names = [str(x) for x in d['file_names']]
    X4 = d['X_tan5_4s']
    subj = np.repeat([int(nm.split('_')[0].replace('Subject', '')) for nm in names], NW)
    src = np.isin(subj, TRAIN)
    t = np.load(TEST_CACHE)
    tnames = [str(x) for x in t['file_names']]
    X4t = t['X_tan5_4s']
    tsubj = np.repeat([int(nm.split('_')[0].replace('Subject', '')) for nm in tnames], NW)
    assert X4.shape[1] == X4t.shape[1] == 950
    print(f'source {src.sum()} windows / target {X4t.shape[0]} windows (labels never read)', flush=True)
    out = {'schema': 'test_shift_audit/v1', 'dataset': 'Zyma',
           'scope': 'test 31-35 cached features only; labels never read; no model selection',
           'disclosure': 'Zyma test 31-35 previously read 2x (exp133 old protocol, exp172 NeuroLM protocol)',
           'n_source_windows': int(src.sum()), 'n_target_windows': int(X4t.shape[0])}
    out['train_vs_test'] = proxy_epsilon(X4[src], X4t)
    # 源内留一被试
    loo = {}
    for s in TRAIN:
        te = subj == s
        loo[str(s)] = proxy_epsilon(X4[src & ~te], X4[te])
    out['internal_leave_one_subject_out'] = loo
    out['internal_mean_eps'] = float(np.mean([v['eps'] for v in loo.values()]))
    out['internal_eps_quantiles'] = quantiles([v['eps'] for v in loo.values()])
    # 目标逐被试
    per_t = {}
    for s in sorted(set(tsubj.tolist())):
        per_t[str(s)] = proxy_epsilon(X4[src], X4t[tsubj == s])
    out['target_per_subject'] = per_t
    out['eps_ratio_test_over_internal'] = out['train_vs_test']['eps'] / out['internal_mean_eps']
    # 切空间几何：目标被试均值到源质心的距离 vs 源内被试到留一质心的距离
    mu_src = {s: X4[subj == s].mean(0) for s in TRAIN}
    all_src = np.concatenate([mu_src[s][None] for s in TRAIN], 0)
    grand = all_src.mean(0)
    d_in = [float(np.linalg.norm(mu_src[s] - (all_src.sum(0) - mu_src[s]) / (len(TRAIN) - 1)))
            for s in TRAIN]
    d_out = {}
    for s in sorted(set(tsubj.tolist())):
        d_out[str(s)] = float(np.linalg.norm(X4t[tsubj == s].mean(0) - grand))
    out['geometry'] = {
        'source_loo_centroid_dist_quantiles': quantiles(d_in),
        'target_centroid_dist': d_out,
        'ratio_mean_target_over_source': float(np.mean(list(d_out.values())) / np.mean(d_in)),
        'note': '切空间欧氏距离；ratio>1 ⇒ 目标被试离源质心更远',
    }
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'train_vs_test': out['train_vs_test'],
                      'internal_mean_eps': out['internal_mean_eps'],
                      'per_subject': per_t, 'geometry': out['geometry']['ratio_mean_target_over_source']},
                     indent=1), flush=True)
    print('wrote', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
