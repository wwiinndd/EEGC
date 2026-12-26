#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_repr_eval.py — 用已保存的 OOF 概率，按 train OOF 选 plan，refit 后 eval 一次。

`tuev_repr.py` 的全量 OOF 扫描已完成（20 个 plan×model 的 OOF 已落盘）；
本脚本不重跑扫描，只补“选中 plan → 全 train 重训 → eval 一次”这一步（开发估计）。
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tuev_repr import feats_variants, clf, macro_ba_weights, met  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='runs/exp105-tuev-repr-20261113')
    ap.add_argument('--features', default='runs/exp100-tuev-opt-20261113/features.npz')
    args = ap.parse_args(argv)
    run = Path(args.run)
    d = np.load(args.features)
    Xtr, ytr, Xte, yte = d['Xtr'], d['ytr'], d['Xte'], d['yte']
    Vtr, Vte = feats_variants(Xtr), feats_variants(Xte)
    rng = np.random.default_rng(20261113)
    results = {}; planmap = {}
    for f in sorted(run.glob('oof_*.npy')):
        key = f.stem[4:]
        o = np.load(f)
        from sklearn.metrics import balanced_accuracy_score
        base = balanced_accuracy_score(ytr, o.argmax(1))
        tuned, w = macro_ba_weights(ytr, o, rng)
        results[key] = {'oof_ba': float(base), 'oof_ba_tuned': float(tuned), 'weights': [float(x) for x in w]}
        # key = variant_model；variant 可能含下划线（shape_peak_et_deep）
        for variant in ('shape_peak', 'shape', 'bp', 'rel'):
            for model in ('et_deep', 'logreg', 'lda', 'et'):
                if key == f'{variant}_{model}':
                    planmap[key] = (variant, model)
    best = max(results, key=lambda k: results[k]['oof_ba_tuned'])
    print('selected by train OOF:', best, results[best]['oof_ba_tuned'], flush=True)
    variant, model = planmap[best]
    m = clf(model); m.fit(Vtr[variant], ytr)
    proba = m.predict_proba(Vte[variant])
    w = np.asarray(results[best]['weights'])
    outd = {'schema': 'tuev_repr_eval/v1', 'train': int(len(ytr)), 'eval': int(len(yte)),
            'selected': best, 'oof': results,
            'eval_base': met(yte, proba.argmax(1)),
            'eval_tuned': met(yte, (proba * w).argmax(1)),
            'note': 'plan selected on train OOF (already saved); refit full train; eval once (development estimate)'}
    (run / 'tuev_repr_eval.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps({k: outd[k] for k in ('selected', 'eval_base', 'eval_tuned')}, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
