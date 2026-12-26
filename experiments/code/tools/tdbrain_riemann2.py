#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_riemann2.py — TDBrain MDD vs healthy：Riemannian tangent 组合（离线，不再读 BDF）。

输入：
- `runs/exp104-tdbrain-riemann-20261113/covs.npz`（26 导 × 6 个协方差：raw/delta..gamma，
  与 exp103 相同的 490 例、同一 70/30 split 种子）；
- `runs/exp103-tdbrain-mdd-opt-20261113/features.npz`（既往 130 维 Welch bandpower，作同口径基线）。

每个 train 折内估 Riemann 均值（只用训练折），再映射切空间；plan/model/权重/阈值全部只在
train OOF 上选，eval 只对 OOF 选中的 plan 跑一次（开发估计，test 已被 exp102/103 用过）。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tdbrain_riemann import riemann_mean, tangent_feats  # noqa: E402

BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    C = 1.0 if kind == 'logreg1' else 0.1
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, class_weight='balanced', C=C))


def met(y, p, proba):
    return {'ba': float(balanced_accuracy_score(y, p)), 'auc': float(roc_auc_score(y, proba)),
            'kappa': float(cohen_kappa_score(y, p)), 'weighted_f1': float(f1_score(y, p, average='weighted'))}


def tune_binary(y, proba, rng, n_iter=600):
    best = (balanced_accuracy_score(y, proba.argmax(1)), 1.0, 0.5)
    for _ in range(n_iter):
        w = float(np.exp(rng.normal(0, 0.6)))
        q = proba[:, 1] * w / (proba[:, 1] * w + proba[:, 0])
        for t in (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
            ba = balanced_accuracy_score(y, (q >= t).astype(int))
            if ba > best[0]:
                best = (ba, w, t)
    return best


def apply_tune(proba, w, t):
    q = proba[:, 1] * w / (proba[:, 1] * w + proba[:, 0])
    return (q >= t).astype(int)


def build_plan(name, T, bp):
    """T: {'raw':..., 'delta':...} 切空间特征；bp: 130 维 bandpower"""
    if name == 'tan_raw':
        return T['raw']
    if name == 'tan5':
        return np.concatenate([T[b] for b in BANDS], axis=1)
    if name == 'tan_raw_bp':
        return np.concatenate([T['raw'], bp], axis=1)
    if name == 'tan5_bp':
        return np.concatenate([T[b] for b in BANDS] + [bp], axis=1)
    if name == 'tan_all_bp':
        return np.concatenate([T['raw']] + [T[b] for b in BANDS] + [bp], axis=1)
    raise KeyError(name)


PLANS = ['bp130', 'tan_raw', 'tan5', 'tan_raw_bp', 'tan5_bp', 'tan_all_bp']


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--covs', default='runs/exp104-tdbrain-riemann-20261113/covs.npz')
    ap.add_argument('--bp', default='runs/exp103-tdbrain-mdd-opt-20261113/features.npz')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    c = np.load(args.covs); bpc = np.load(args.bp)
    y, ids, tr, te = c['y'], c['ids'], c['tr'], c['te']
    assert (bpc['ids'] == ids).all() and (bpc['tr'] == tr).all()
    bp = bpc['X'].astype(np.float64)
    covs = {b: c[b].astype(np.float64) for b in ['raw'] + BANDS}
    print('n', len(y), 'train', len(tr), 'eval', len(te), 'ch', covs['raw'].shape[1], flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(tr)), y[tr], ids[tr]))
    rng = np.random.default_rng(20261113)
    oof = {}; results = {}
    for name in PLANS:
        for kind in ('lda', 'logreg1', 'logreg01'):
            oof[(name, kind)] = np.zeros((len(tr), 2))
    for fi, (a, b) in enumerate(folds):
        ia, ib = tr[a], tr[b]
        refs = {band: riemann_mean(covs[band][ia]) for band in ['raw'] + BANDS}
        Ttr = {band: tangent_feats(covs[band][ia], refs[band]) for band in refs}
        Tva = {band: tangent_feats(covs[band][ib], refs[band]) for band in refs}
        Xtr = {name: build_plan(name, Ttr, bp[ia]) if name != 'bp130' else bp[ia] for name in PLANS}
        Xva = {name: build_plan(name, Tva, bp[ib]) if name != 'bp130' else bp[ib] for name in PLANS}
        for name in PLANS:
            for kind in ('lda', 'logreg1', 'logreg01'):
                m = clf(kind); m.fit(Xtr[name], y[ia]); oof[(name, kind)][b] = m.predict_proba(Xva[name])
        print('fold', fi + 1, 'done', flush=True)

    for (name, kind), o in oof.items():
        base = balanced_accuracy_score(y[tr], o.argmax(1))
        ba_t, w, t = tune_binary(y[tr], o, rng)
        results[f'{name}_{kind}'] = {'oof_ba': float(base), 'oof_ba_tuned': float(ba_t),
                                     'w': float(w), 'thr': float(t),
                                     'oof_auc': float(roc_auc_score(y[tr], o[:, 1]))}
        print(f'{name}_{kind}: base {base:.4f} tuned {ba_t:.4f} auc {results[f"{name}_{kind}"]["oof_auc"]:.4f}', flush=True)
    np.savez_compressed(Path(args.out) / 'oof_probs.npz', **{f'{name}__{kind}': o.astype(np.float32)
                                                            for (name, kind), o in oof.items()})

    best = max(results, key=lambda k: results[k]['oof_ba_tuned'])
    print('selected by train OOF:', best, flush=True)

    # eval 一次：选中 plan 在完整 train 上重估 Riemann 均值，再预测 eval
    name, kind = best.rsplit('_', 1)
    refs = {band: riemann_mean(covs[band][tr]) for band in ['raw'] + BANDS}
    Xtr = {b: tangent_feats(covs[b][tr], refs[b]) for b in refs}
    Xte = {b: tangent_feats(covs[b][te], refs[b]) for b in refs}
    A = build_plan(name, Xtr, bp[tr]) if name != 'bp130' else bp[tr]
    B = build_plan(name, Xte, bp[te]) if name != 'bp130' else bp[te]
    m = clf(kind); m.fit(A, y[tr]); proba = m.predict_proba(B)
    r = results[best]
    # 同 split 的既往最强基线（缓存 bp130 + logreg1，阈值只在 train OOF 调）
    ob = results['bp130_logreg1']
    m0 = clf('logreg1'); m0.fit(bp[tr], y[tr]); proba0 = m0.predict_proba(bp[te])
    outd = {'schema': 'tdbrain_riemann2/v1', 'n': len(y), 'n_train': len(tr), 'n_eval': len(te),
            'selected': best, 'oof_results': results,
            'eval_selected_base': met(y[te], proba.argmax(1), proba[:, 1]),
            'eval_selected_tuned': met(y[te], apply_tune(proba, r['w'], r['thr']), proba[:, 1]),
            'eval_bp130_logreg1_tuned': met(y[te], apply_tune(proba0, ob['w'], ob['thr']), proba0[:, 1]),
            'note': 'Riemann means fit on train folds only; plan/model/weights/threshold from train OOF; eval once for selected plan (development estimate)'}
    (out / 'tdbrain_riemann2.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({k: outd[k] for k in ('selected', 'eval_selected_base', 'eval_selected_tuned',
                                           'eval_bp130_logreg1_tuned')}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
