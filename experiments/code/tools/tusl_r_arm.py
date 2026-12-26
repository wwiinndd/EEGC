#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_r_arm.py — TUSL R 臂：修正规则（delta+theta，去 alpha）vs 旧规则。

规则（固定打分，不训练）：
- 旧：bckg = z(alpha) − z(slow)；slow = z(slow) − z(alpha) + .3·z(beta)；seiz = z(beta)
- 新：bckg = −z(slow)；slow = z(slow)；seiz = z(beta)
其中 slow = delta+theta 的 19 导平均。
标准化只在训练折上估（patient-grouped 5 折），验证折用训练折的均值/方差。
同时报告 slow-vs-bckg AUC。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tusl_rf import anns, edf_segments, feats  # noqa: E402


def raw_scores(F, relative=False):
    """relative=True 时用每导去均值的相对功率（F - F.mean(axis=1)）。"""
    G = (F - F.mean(axis=1, keepdims=True)) if relative else F
    slow = G[:, 0:2, :].mean(axis=(1, 2)); alpha = G[:, 2, :].mean(axis=1); beta = G[:, 3, :].mean(axis=1)
    return np.stack([slow, alpha, beta], axis=1)


def make_scores(S, old):
    """S: 标准化后的 (n,3) = [slow, alpha, beta]"""
    slow, alpha, beta = S[:, 0], S[:, 1], S[:, 2]
    if old:
        return np.stack([alpha - slow, slow - alpha + .3 * beta, beta], axis=1)
    return np.stack([-slow, slow, beta], axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); args = ap.parse_args(argv)
    X, y, pat = edf_segments(anns()); F = feats(X)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res = {'schema': 'tusl_r_arm/v1', 'n': int(len(y)), 'patients': int(len(set(pat))),
           'cv': 'patient-grouped 5-fold; standardization from training fold only'}
    for dom in (False, True):
        Sraw = raw_scores(F, relative=dom)
        for name, old in (('old_with_alpha', True), ('new_delta_theta', False)):
            pred = np.empty(len(y), dtype=int)
            for a, b in GroupKFold(n_splits=5).split(Sraw, y, pat):
                mu = Sraw[a].mean(0); sd = Sraw[a].std(0) + 1e-9
                Rb = make_scores((Sraw[b] - mu) / sd, old)
                pred[b] = Rb.argmax(1)
            m = np.isin(y, [0, 1])
            Sg = make_scores((Sraw[m] - Sraw.mean(0)) / (Sraw.std(0) + 1e-9), old)
            auc = roc_auc_score((y[m] == 1).astype(int), Sg[:, 1] - Sg[:, 0])
            key = ('rel_' if dom else 'abs_') + name
            res[key] = {'ba': float(balanced_accuracy_score(y, pred)),
                        'kappa': float(cohen_kappa_score(y, pred)),
                        'weighted_f1': float(f1_score(y, pred, average='weighted')),
                        'recall': [float(recall_score(y, pred, labels=[k], average='macro')) for k in range(3)],
                        'slow_vs_bckg_auc_globalZ': float(auc)}
            print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[key].items()}, flush=True)
    (out / 'tusl_r_arm.json').write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
