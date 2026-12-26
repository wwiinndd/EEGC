#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_band_table.py — TUSL 三类的相对频带功率实测表（为 R-TUSL-1 提供【实测】补证）。

只做统计，不训练分类器：每组（bckg/slow/seiz）的 19 导平均相对频带功率，
Mann-Whitney slow vs bckg / seiz vs bckg，并给 Cliff's delta 效应量。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tusl_rf import anns, edf_segments, feats, BANDS  # noqa: E402

BANDN = ['delta', 'theta', 'alpha', 'beta', 'gamma']
CLSN = {0: 'bckg', 1: 'slow', 2: 'seiz'}


def cliffs_delta(a, b):
    a = np.asarray(a); b = np.asarray(b)
    gt = sum((x > y) for x in a for y in b)
    lt = sum((x < y) for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); args = ap.parse_args(argv)
    rows = anns()
    X, y, pat = edf_segments(rows)
    print('segments', len(X), 'patients', len(set(pat)), flush=True)
    F = feats(X)                       # (n,5,19) log band power
    rel = F - F.mean(axis=1, keepdims=True)
    R = rel.mean(axis=2)               # (n,5) 19 导平均相对功率
    # 候选 R 打分在 slow vs bckg 上的可分性（无训练，仅方向性核对）
    z = (R - R.mean(0)) / (R.std(0) + 1e-9)
    mask = np.isin(y, [0, 1]); lab = (y[mask] == 1).astype(int)
    scores = {
        'delta_theta': z[mask, 0] + z[mask, 1],
        'delta_theta_minus_alpha': z[mask, 0] + z[mask, 1] - z[mask, 2],
        'delta_theta_minus_beta_gamma': z[mask, 0] + z[mask, 1] - z[mask, 3] - z[mask, 4],
        'delta_only': z[mask, 0],
    }
    aucs = {k: float(roc_auc_score(lab, v)) for k, v in scores.items()}
    print('slow-vs-bckg AUC:', {k: round(v, 4) for k, v in aucs.items()}, flush=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res = {'schema': 'tusl_band_table/v1', 'n_segments': int(len(y)), 'n_patients': int(len(set(pat))),
           'bands': BANDN, 'classes': {}}
    for c, name in CLSN.items():
        m = y == c
        res['classes'][name] = {'n': int(m.sum()),
                                'ifreq_mean': {BANDN[b]: float(R[m, b].mean()) for b in range(5)},
                                'ifreq_sd': {BANDN[b]: float(R[m, b].std()) for b in range(5)}}
    for other, oname in ((1, 'slow'), (2, 'seiz')):
        res[f'{oname}_vs_bckg'] = {}
        for b in range(5):
            a = R[y == other, b]; c = R[y == 0, b]
            u = mannwhitneyu(a, c, alternative='two-sided')
            res[f'{oname}_vs_bckg'][BANDN[b]] = {'u_p': float(u.pvalue), 'cliffs_delta': float(cliffs_delta(a, c)),
                                                 'mean_diff': float(a.mean() - c.mean())}
    res['slow_vs_bckg_auc'] = aucs
    res['score_note'] = 'scores standardized on all 299 segments (unsupervised); evaluated on slow vs bckg only'
    np.savez_compressed(out / 'rel_power.npz', R=R.astype(np.float32), y=y, pat=pat)
    (out / 'band_table.json').write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    for c in ('bckg', 'slow', 'seiz'):
        print(c, {b: round(res['classes'][c]['ifreq_mean'][b], 3) for b in BANDN})
    for k in ('slow_vs_bckg', 'seiz_vs_bckg'):
        print(k, {b: (round(v['mean_diff'], 3), round(v['u_p'], 4)) for b, v in res[k].items()})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
