#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_models2.py — TDBrain MDD vs healthy：切空间 plan 的 OOF 选型 + 一次 eval。

前置：`tdbrain_tangent_cache.py` 已把每折切空间特征与 bp130 缓存好（无泄漏）。
plan/model/类权重/阈值全部只在 train OOF 上选；eval 只对选中 plan 跑一次（开发估计）。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))

TAN5 = ['delta', 'theta', 'alpha', 'beta', 'gamma']


def clf(kind):
    if kind == 'lda_svd':
        return make_pipeline(StandardScaler(), LDA(solver='svd'))
    if kind == 'lda_shrink':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    C = {'logreg1': 1.0, 'logreg05': 0.5, 'logreg01': 0.1}[kind]
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=C))


def met(y, p, proba):
    return {'ba': float(balanced_accuracy_score(y, p)), 'auc': float(roc_auc_score(y, proba)),
            'kappa': float(cohen_kappa_score(y, p)), 'weighted_f1': float(f1_score(y, p, average='weighted'))}


def tune_binary(y, proba, rng, n_iter=800):
    best = (balanced_accuracy_score(y, proba.argmax(1)), 1.0, 0.5)
    for _ in range(n_iter):
        w = float(np.exp(rng.normal(0, 0.6)))
        q = proba[:, 1] * w / (proba[:, 1] * w + proba[:, 0])
        for t in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
            ba = balanced_accuracy_score(y, (q >= t).astype(int))
            if ba > best[0]:
                best = (ba, w, t)
    return best


def apply_tune(proba, w, t):
    q = proba[:, 1] * w / (proba[:, 1] * w + proba[:, 0])
    return (q >= t).astype(int)


def plan_matrix(prefix, store, bp):
    """prefix: 'f0_tr' / 'f0_va' / 'full_tr' / 'full_te'；bp 为该子集对应的 bandpower。"""
    def g(name):
        return store[f'{prefix}_{name}']
    def bpf():
        return bp
    plans = {
        'tan_raw': g('raw'),
        'tan5': np.concatenate([g(b) for b in TAN5], axis=1),
        'tan_raw_bp': np.concatenate([g('raw'), bpf()], axis=1),
        'tan5_bp': np.concatenate([g(b) for b in TAN5] + [bpf()], axis=1),
        'tan_all_bp': np.concatenate([g('raw')] + [g(b) for b in TAN5] + [bpf()], axis=1),
    }
    return plans


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--tan', default='runs/exp108-tdbrain-tan-cache-20261113/tangent_folds.npz')
    ap.add_argument('--bp', default='runs/exp108-tdbrain-tan-cache-20261113/bp130.npz')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    s = np.load(args.tan); b = np.load(args.bp)
    y, ids, tr, te = s['y'], s['ids'], s['tr'], s['te']
    bp = b['X']
    assert (b['ids'] == ids).all() and (b['tr'] == tr).all()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261113)
    n_folds = int(s['n_folds'])
    kinds = ['logreg1', 'logreg05', 'lda_svd']
    PLANS = ['bp130', 'tan_raw', 'tan5', 'tan_raw_bp', 'tan5_bp', 'tan_all_bp']
    oof = {(p, k): np.zeros((len(tr), 2)) for p in PLANS for k in kinds}
    for fi in range(n_folds):
        ia, ib = s[f'f{fi}_a'], s[f'f{fi}_b']
        Ptr = plan_matrix(f'f{fi}_tr', s, bp[ia])
        Pva = plan_matrix(f'f{fi}_va', s, bp[ib])
        pos = {v: k for k, v in enumerate(tr)}
        loc_b = np.array([pos[v] for v in ib])
        ytr = y[ia]
        for plan in PLANS:
            Xtr = bp[ia] if plan == 'bp130' else Ptr[plan]
            Xva = bp[ib] if plan == 'bp130' else Pva[plan]
            for kind in kinds:
                if plan == 'bp130' and kind != 'logreg1':
                    continue
                m = clf(kind); m.fit(Xtr, ytr)
                oof[(plan, kind)][loc_b] = m.predict_proba(Xva)
        print('fold', fi + 1, 'done', flush=True)
    results = {}
    for (plan, kind), o in oof.items():
        if plan == 'bp130' and kind != 'logreg1':
            continue
        base = balanced_accuracy_score(y[tr], o.argmax(1))
        ba_t, w, t = tune_binary(y[tr], o, rng)
        results[f'{plan}_{kind}'] = {'oof_ba': float(base), 'oof_ba_tuned': float(ba_t), 'w': float(w),
                                     'thr': float(t), 'oof_auc': float(roc_auc_score(y[tr], o[:, 1]))}
        print(f'{plan}_{kind}: base {base:.4f} tuned {ba_t:.4f} auc {results[f"{plan}_{kind}"]["oof_auc"]:.4f}', flush=True)
    np.savez_compressed(out / 'oof_probs.npz', **{f'{p}__{k}': o.astype(np.float32) for (p, k), o in oof.items()})
    best = max(results, key=lambda k: results[k]['oof_ba_tuned'])
    print('selected by train OOF:', best, flush=True)
    plan, kind = best.rsplit('_', 1)
    Ptr = plan_matrix('full_tr', s, bp[tr])
    Pte = plan_matrix('full_te', s, bp[te])
    A = bp[tr] if plan == 'bp130' else Ptr[plan]
    B = bp[te] if plan == 'bp130' else Pte[plan]
    m = clf(kind); m.fit(A, y[tr]); proba = m.predict_proba(B)
    r = results[best]
    ob = results['bp130_logreg1']
    m0 = clf('logreg1'); m0.fit(bp[tr], y[tr]); proba0 = m0.predict_proba(bp[te])
    outd = {'schema': 'tdbrain_models2/v1', 'n': len(y), 'n_train': len(tr), 'n_eval': len(te),
            'selected': best, 'oof_results': results,
            'eval_selected_base': met(y[te], proba.argmax(1), proba[:, 1]),
            'eval_selected_tuned': met(y[te], apply_tune(proba, r['w'], r['thr']), proba[:, 1]),
            'eval_bp130_logreg1_tuned': met(y[te], apply_tune(proba0, ob['w'], ob['thr']), proba0[:, 1]),
            'note': 'tangent refs fit on train folds only; plan/model/weights/threshold from train OOF; eval once for selected plan (development)'}
    (out / 'tdbrain_models2.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({k: outd[k] for k in ('selected', 'eval_selected_base', 'eval_selected_tuned',
                                           'eval_bp130_logreg1_tuned')}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
