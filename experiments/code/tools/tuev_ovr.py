#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_ovr.py — TUEV one-vs-rest 概率 + 决策规则（不用单层 6 类）。

依据（exp119 probe）：pled AUC .864、eyem .927 单类可分性很高，但单层 6 类 argmax 只给到
recall .545/.82，spsw 甚至 0。这里对每类训练平衡二分类，再在 OOF 上选决策规则：
  a) argmax p_k
  b) p_k / prior_k^alpha（alpha ∈ [0,1]，OOF 选）
  c) 随机类权重（600 组，OOF 选）
特征 = morph(284) + shape(117)，只用 exp100/exp113 缓存；eval 只在 OOF 明显超过 .58 时跑一次。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tuev_repr import feats_variants, met  # noqa: E402


def fit_one(X, z, a, b, C):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=C))
    m.fit(X[a], z[a])
    return m.predict_proba(X[b])[:, 1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='runs/exp100-tuev-opt-20261113/features.npz')
    ap.add_argument('--morph', default='runs/exp113-tuev-morph-20261113/morph.npz')
    ap.add_argument('--out', required=True)
    ap.add_argument('--C', type=float, default=1.0)
    ap.add_argument('--njobs', type=int, default=6)
    args = ap.parse_args(argv)
    d = np.load(args.features); mo = np.load(args.morph)
    y, g = d['ytr'], d['gtr']; yte = d['yte']
    V = feats_variants(d['Xtr']); Ve = feats_variants(d['Xte'])
    X = np.concatenate([mo['Xtr'], V['shape']], axis=1)
    Xe = np.concatenate([mo['Xte'], Ve['shape']], axis=1)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, g))
    tasks = [(k, fi) for k in range(6) for fi in range(len(folds))]
    def job(k, fi):
        a, b = folds[fi]
        z = (y == k).astype(int)
        return k, fi, b, fit_one(X, z, a, b, args.C)
    res = Parallel(n_jobs=args.njobs, verbose=0)(delayed(job)(k, fi) for k, fi in tasks)
    oof = np.zeros((len(y), 6))
    for k, fi, b, p in res:
        oof[b, k] = p
    prior = np.bincount(y, minlength=6) / len(y)
    rng = np.random.default_rng(20261113)
    results = {}
    results['argmax'] = {'ba': float(balanced_accuracy_score(y, oof.argmax(1)))}
    best_alpha = (results['argmax']['ba'], 0.0)
    for alpha in (0.25, 0.5, 0.75, 1.0):
        ba = balanced_accuracy_score(y, (oof / prior ** alpha).argmax(1))
        if ba > best_alpha[0]:
            best_alpha = (ba, alpha)
    results['prior_alpha'] = {'ba': float(best_alpha[0]), 'alpha': float(best_alpha[1])}
    # 随机类权重
    best_w = (results['argmax']['ba'], np.ones(6))
    for _ in range(600):
        w = np.exp(rng.normal(0, 0.4, 6)); w /= w.mean()
        ba = balanced_accuracy_score(y, (oof * w).argmax(1))
        if ba > best_w[0]:
            best_w = (ba, w)
    results['weight_tuned'] = {'ba': float(best_w[0]), 'weights': [float(x) for x in best_w[1]]}
    # 选最佳规则
    best = max(results, key=lambda k2: results[k2]['ba'])
    if best == 'argmax':
        p = oof.argmax(1)
    elif best == 'prior_alpha':
        p = (oof / prior ** best_alpha[1]).argmax(1)
    else:
        p = (oof * best_w[1]).argmax(1)
    results['selected_rule'] = best
    results['selected_recall'] = [float(recall_score(y, p, labels=[k], average='macro')) for k in range(6)]
    results['selected_kappa'] = float(cohen_kappa_score(y, p))
    print('OOF:', {k: (round(v['ba'], 4) if isinstance(v, dict) else v) for k, v in results.items() if k != 'selected_recall'}, flush=True)
    outd = {'schema': 'tuev_ovr/v1', 'train': int(len(y)), 'dim': int(X.shape[1]),
            'oof': results, 'eval': None,
            'note': 'OvR logreg probabilities + decision-rule selection on train OOF'}
    # eval：仅在 OOF 明显超过既有 .58 时才跑，且标明开发估计
    if results[best]['ba'] > 0.58:
        pe = np.zeros((len(yte), 6))
        for k in range(6):
            z = (y == k).astype(int)
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=args.C))
            m.fit(X, z)
            pe[:, k] = m.predict_proba(Xe)[:, 1]
        if best == 'argmax':
            pred = pe.argmax(1)
        elif best == 'prior_alpha':
            pred = (pe / prior ** best_alpha[1]).argmax(1)
        else:
            pred = (pe * best_w[1]).argmax(1)
        outd['eval'] = met(yte, pred)
        print('eval:', {k: round(v, 4) for k, v in outd['eval'].items() if k != 'recall'}, flush=True)
    else:
        print('OOF 未超过 .58，按纪律不跑 eval', flush=True)
    np.savez_compressed(out / 'oof_ovr.npz', oof=oof.astype(np.float32))
    (out / 'tuev_ovr.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
