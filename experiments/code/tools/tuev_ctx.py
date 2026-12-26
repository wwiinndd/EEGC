#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_ctx.py — TUEV 邻窗上下文（只用文件名重建窗口顺序，不 reread pkl）。

动机：TUEV 的 2 s 窗是同一 EDF 内按序切出的；spike-wave / 周期性放电跨相邻窗，
单窗 bandpower 丢掉这部分。缓存特征（exp100，80 维）行序 = 排序后的 pkl 列表，
可以用文件名里的窗口序号重建 prev/next 邻接，不需要再读 113k pkl。

选择（模型/权重）只在 train OOF；eval 对选中 plan 只跑一次（开发估计）。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
BASE = Path('/home/argonaut/DataDisk/Event/TUEV/v2.0.1/TUEV_refine')
from tools.tuev_repr import feats_variants, macro_ba_weights, met  # noqa: E402


def order(split):
    """返回按 (base, 窗口序号) 排序的文件列表（与缓存 X 行序一致）。"""
    files = sorted((BASE / split).glob('*.pkl'))
    rows = []
    for i, p in enumerate(files):
        stem = p.stem                       # e.g. aaaaaaar_00000001-37
        base, _, idx = stem.rpartition('-')
        rows.append((base, int(idx), i))
    rows.sort(key=lambda t: (t[0], t[1]))
    return rows, len(files)


def ctx_feats(F, rows):
    """F: (n,d)；rows: [(base, idx, orig_idx)] 排序后；返回 (n,d*3) 按原始行序。"""
    n, d = F.shape
    prev = np.arange(n); nxt = np.arange(n)
    for k, (base, idx, orig) in enumerate(rows):
        if k > 0 and rows[k - 1][0] == base:
            prev[orig] = rows[k - 1][2]
        if k + 1 < n and rows[k + 1][0] == base:
            nxt[orig] = rows[k + 1][2]
    return np.concatenate([F[prev], F, F[nxt]], axis=1)


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    if kind == 'logreg1':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced', C=1.0))
    if kind == 'logreg01':
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight='balanced', C=0.1))
    if kind == 'et':
        return ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, max_features='sqrt',
                                    class_weight='balanced_subsample', n_jobs=-1, random_state=20261113)
    raise KeyError(kind)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='runs/exp100-tuev-opt-20261113/features.npz')
    ap.add_argument('--out', required=True)
    ap.add_argument('--models', default='logreg1,logreg01,lda')
    args = ap.parse_args(argv)
    d = np.load(args.features)
    Xtr, ytr, gtr = d['Xtr'], d['ytr'], d['gtr']
    Xte, yte = d['Xte'], d['yte']
    tr_rows, ntr = order('processed_train'); te_rows, nte = order('processed_eval')
    assert ntr == len(Xtr) and nte == len(Xte), (ntr, nte, Xtr.shape, Xte.shape)
    print('orders ok', ntr, nte, flush=True)
    Vtr, Vte = feats_variants(Xtr), feats_variants(Xte)
    variants = {}
    for name in ('bp', 'shape'):
        variants[f'{name}_ctx'] = (ctx_feats(Vtr[name], tr_rows), ctx_feats(Vte[name], te_rows))
    variants['bp_rel_ctx'] = (ctx_feats(np.concatenate([Vtr['bp'], Vtr['rel']], 1), tr_rows),
                              ctx_feats(np.concatenate([Vte['bp'], Vte['rel']], 1), te_rows))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261113)
    folds = list(GroupKFold(n_splits=5).split(np.zeros(len(ytr)), ytr, gtr))
    results = {}; planmap = {}
    for vname, (A, B) in variants.items():
        for kind in args.models.split(','):
            X = A
            oof = np.zeros((len(ytr), 6))
            for a, b in folds:
                m = clf(kind); m.fit(X[a], ytr[a]); oof[b] = m.predict_proba(X[b])
            base = balanced_accuracy_score(ytr, oof.argmax(1))
            tuned, w = macro_ba_weights(ytr, oof, rng)
            key = f'{vname}_{kind}'
            results[key] = {'oof_ba': float(base), 'oof_ba_tuned': float(tuned), 'weights': [float(x) for x in w]}
            planmap[key] = (vname, kind)
            np.save(out / f'oof_{key}.npy', oof.astype(np.float32))
            print(f'{key}: base {base:.4f} tuned {tuned:.4f}', flush=True)
    best = max(results, key=lambda k: results[k]['oof_ba_tuned'])
    print('selected by train OOF:', best, flush=True)
    vname, kind = planmap[best]
    A, B = variants[vname]
    prober = clf(kind); prober.fit(A, ytr); proba = prober.predict_proba(B)
    w = np.asarray(results[best]['weights'])
    outd = {'schema': 'tuev_ctx/v1', 'train': int(len(ytr)), 'eval': int(len(yte)),
            'selected': best, 'oof': results,
            'eval_base': met(yte, proba.argmax(1)),
            'eval_tuned': met(yte, (proba * w).argmax(1)),
            'note': 'window adjacency rebuilt from filenames; models/weights selected on train OOF; eval once (development)'}
    (out / 'tuev_ctx.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({k: outd[k] for k in ('selected', 'eval_base', 'eval_tuned')}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
