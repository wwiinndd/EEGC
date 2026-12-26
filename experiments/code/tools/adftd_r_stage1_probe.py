#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_r_stage1_probe.py — ADFTD Stage1 规则归因：.667 到底来自 alpha 还是 delta/theta？

无训练、纯规则评估（所以不需要 split）：
- R-ADFTD-1 score = -mean_rel_alpha（alpha 低 → 异常）；
- R-ADFTD-2 score = mean_rel(delta)+mean_rel(theta)（慢化 → 异常）；
- 组合 = z(alpha_slow 综合)。
对 C vs (A/F) 计算 BA、C/A/F 各自的 recall，并给 AD、FTD 分开的异常判出率，
用来回答「A/F 合并」是否只是「借 AD 信号识别任何异常」。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.adftd_rf import subjects, read_feats, bank  # noqa: E402

BANDN = ['delta', 'theta', 'alpha', 'beta', 'gamma']


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); args = ap.parse_args(argv)
    items = subjects()
    F = []
    for i, it in enumerate(items):
        f = read_feats(it['path'])          # (n,5,19) log bandpower per 10 s segment
        F.append(f.mean(axis=0))            # (5,19) subject-level
        if (i + 1) % 20 == 0:
            print('read', i + 1, flush=True)
    F = np.asarray(F) - np.asarray(F).mean(axis=1, keepdims=True)   # 相对功率
    groups = np.array([it['group'] for it in items])
    rel = F.mean(axis=2)                    # (88,5) 19 导平均
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    scores = {
        'alpha_only': -z(rel[:, 2]),
        'slow_only': z(rel[:, 0] + rel[:, 1]),
        'alpha_plus_slow': -z(rel[:, 2]) + z(rel[:, 0] + rel[:, 1]),
        'slow_minus_alpha': z(rel[:, 0] + rel[:, 1]) - z(rel[:, 2]),
    }
    abn = groups != 0                        # A=1, F=2, C=0
    out = {'schema': 'adftd_stage1_probe/v1', 'n': len(items),
           'groups': {'C': int((groups == 0).sum()), 'A': int((groups == 1).sum()), 'F': int((groups == 2).sum())},
           'band_rel_mean_by_group': {}, 'scores': {}}
    for g, name in ((0, 'C'), (1, 'A'), (2, 'F')):
        out['band_rel_mean_by_group'][name] = {BANDN[b]: float(rel[groups == g, b].mean()) for b in range(5)}
    for sname, s in scores.items():
        thr = 0.0
        pred_abn = s > thr
        ba = balanced_accuracy_score(abn, pred_abn)
        auc = roc_auc_score(abn, s)
        out['scores'][sname] = {
            'ba': float(ba), 'auc': float(auc),
            'recall_abn': float(pred_abn[abn].mean()), 'recall_C': float((~pred_abn[~abn]).mean()),
            'AD_flagged': float(pred_abn[groups == 1].mean()), 'FTD_flagged': float(pred_abn[groups == 2].mean()),
        }
        print(sname, {k: round(v, 3) for k, v in out['scores'][sname].items()}, flush=True)
    p = Path(args.out); p.mkdir(parents=True, exist_ok=True)
    (p / 'stage1_probe.json').write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
