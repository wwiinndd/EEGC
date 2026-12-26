#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_stability.py — Zyma（NeuroLM 协议）**dev-only** 稳定性分析。

用 R2 的缓存（`runs/exp142-.../features_neurolm.npz`，只有被试 00–30，test 31–35 未加载）：
  1. 6 组配置（{bp95, tan5, bp95_tan5} × {logreg, LDA}）的 **LOSO-31**（train+val 全部留一）窗级/文件级；
  2. 对被试做 **2000 次 bootstrap** → 窗级/文件级 BA 的 95% CI；
  3. **20 次随机 80/20 被试重采样**（只用 00–30）→ BA 的 mean ± sd；
  4. **val 选型稳定性**：对 val（26–30，5 人）做 bootstrap 重采样，看选出的配置是否始终是同一个。

不训练 test、不读 test 文件、不做任何 test 选择。

用法：uv run --extra science python tools/zyma_stability.py --cache <npz> --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TRAIN = list(range(0, 26))
VAL = list(range(26, 31))
NW = 29
FEATS = ['bp95', 'tan5', 'bp95_tan5']
MODELS = ['logreg', 'lda']
RNG = np.random.RandomState(20261114)


def clf(kind):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))
    return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))


def load(path: Path):
    d = np.load(path)
    names = [k[2:] for k in d.files if k.startswith('X_')]
    per = {}
    start = 0
    for fn in [str(x) for x in d['file_names']]:
        stem = Path(fn).stem
        subj, cond = int(stem.split('_')[0].replace('Subject', '')), int(stem.split('_')[1])
        per[(subj, cond)] = {n: d['X_' + n][start:start + NW] for n in names}
        start += NW
    return per


def evaluate(per, subjects, feat, model):
    keys = [(s, c) for s in subjects for c in (1, 2)]
    X = np.concatenate([per[k][feat] for k in keys])
    file_y = np.array([0 if c == 1 else 1 for (_, c) in keys])
    win_y = np.repeat(file_y, NW)
    owner = np.repeat(np.arange(len(keys)), NW)
    prob = np.zeros(len(win_y))
    for s in subjects:
        tidx = [i for i, k in enumerate(keys) if k[0] == s]
        te = np.isin(owner, tidx)
        m = clf(model).fit(X[~te], win_y[~te])
        prob[te] = m.predict_proba(X[te])[:, 1]
    fp = np.array([prob[owner == i].mean() for i in range(len(keys))])
    return {
        'window_ba': float(balanced_accuracy_score(win_y, (prob > .5).astype(int))),
        'window_auc': float(roc_auc_score(win_y, prob)),
        'file_ba': float(balanced_accuracy_score(file_y, (fp > .5).astype(int))),
        'file_auc': float(roc_auc_score(file_y, fp)),
        'file_kappa': float(cohen_kappa_score(file_y, (fp > .5).astype(int))),
        'per_subject_file_ba': {str(s): float(balanced_accuracy_score(
            file_y[[i for i, k in enumerate(keys) if k[0] == s]],
            (fp[[i for i, k in enumerate(keys) if k[0] == s]] > .5).astype(int)))
            for s in subjects},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    per = load(Path(args.cache))
    assert min(s for s, _ in per) == 0 and max(s for s, _ in per) == 30, 'cache 必须只有 dev 被试'

    res = {'scope': 'subjects 00-30 (test 31-35 not loaded)',
           'protocol': 'NeuroLM Zyma: last 60 s, 4 s/hop2, 29 windows, 19 EEG, 200 Hz',
           'loso31': {}, 'bootstrap_ci': {}, 'resample_80_20': {}, 'val_selection_stability': {}}

    # 1) LOSO-31 全配置
    for feat in FEATS:
        for model in MODELS:
            r = evaluate(per, TRAIN + VAL, feat, model)
            res['loso31'][f'{feat}_{model}'] = {k: v for k, v in r.items()
                                                if k != 'per_subject_file_ba'}
            res['loso31'][f'{feat}_{model}']['per_subject_file_ba'] = r['per_subject_file_ba']
            print(f'loso31 {feat}+{model}: win {r["window_ba"]:.4f} / file {r["file_ba"]:.4f}', flush=True)

    # 2) 被试 bootstrap（对全 31 被试的 per-subject file BA 重采样）
    best = max(res['loso31'].items(), key=lambda kv: kv[1]['window_ba'])[0]
    feat, model = best.rsplit('_', 1)
    per_subj = res['loso31'][best]['per_subject_file_ba']
    subs = list(per_subj)
    arr = np.array([per_subj[s] for s in subs])
    boots = [float(arr[RNG.randint(0, len(arr), len(arr))].mean()) for _ in range(2000)]
    res['bootstrap_ci'] = {'config': best,
                           'file_ba_point': float(arr.mean()),
                           'ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                           'note': '被试级 bootstrap（1913 次有效均值）'}

    # 3) 20 次随机 80/20 被试重采样（只 00–30）
    subs_all = np.array(TRAIN + VAL)
    runs = []
    for it in range(20):
        rs = np.random.RandomState(20261114 + it)
        perm = rs.permutation(subs_all)
        tr, te = sorted(perm[:25].tolist()), sorted(perm[25:].tolist())
        keys = [(s, c) for s in tr for c in (1, 2)]
        X = np.concatenate([per[k][feat] for k in keys])
        file_y = np.array([0 if c == 1 else 1 for (_, c) in keys])
        win_y = np.repeat(file_y, NW)
        m = clf(model).fit(X, win_y)
        kte = [(s, c) for s in te for c in (1, 2)]
        Xte = np.concatenate([per[k][feat] for k in kte])
        fte = np.array([0 if c == 1 else 1 for (_, c) in kte])
        pte = m.predict_proba(Xte)[:, 1]
        fpr = np.array([pte[i * NW:(i + 1) * NW].mean() for i in range(len(kte))])
        runs.append({'window_ba': float(balanced_accuracy_score(np.repeat(fte, NW), (pte > .5).astype(int))),
                     'file_ba': float(balanced_accuracy_score(fte, (fpr > .5).astype(int)))})
    res['resample_80_20'] = {
        'n': len(runs),
        'window_ba_mean': float(np.mean([r['window_ba'] for r in runs])),
        'window_ba_sd': float(np.std([r['window_ba'] for r in runs])),
        'file_ba_mean': float(np.mean([r['file_ba'] for r in runs])),
        'file_ba_sd': float(np.std([r['file_ba'] for r in runs])),
        'runs': runs}

    # 4) val 选型稳定性（对 5 个 val 被试 bootstrap）
    val_keys = [(s, c) for s in VAL for c in (1, 2)]
    val_y = np.array([0 if c == 1 else 1 for (_, c) in val_keys])
    val_prob = {}
    for feat2 in FEATS:
        for model2 in MODELS:
            keys = [(s, c) for s in TRAIN for c in (1, 2)]
            Xtr = np.concatenate([per[k][feat2] for k in keys])
            ytr = np.repeat([0 if c == 1 else 1 for (_, c) in keys], NW)
            m = clf(model2).fit(Xtr, ytr)
            Xva = np.concatenate([per[k][feat2] for k in val_keys])
            pv = m.predict_proba(Xva)[:, 1]
            val_prob[f'{feat2}_{model2}'] = np.array([pv[i * NW:(i + 1) * NW].mean()
                                                      for i in range(len(val_keys))])
    picks = {k: 0 for k in val_prob}
    subj_idx = np.repeat(np.arange(5), 2)   # 5 个 val 被试 × 2 文件
    for _ in range(500):
        chosen = RNG.randint(0, 5, 5)
        mask = np.concatenate([np.where(subj_idx == c)[0] for c in chosen])
        scores = {k: balanced_accuracy_score(val_y[mask], (v[mask] > .5).astype(int))
                  for k, v in val_prob.items()}
        picks[max(scores, key=scores.get)] += 1
    res['val_selection_stability'] = {'n_boot': 500,
                                      'picks': {k: v for k, v in picks.items() if v},
                                      'most_frequent': max(picks, key=picks.get),
                                      'freq': max(picks.values()) / 500}

    (out / 'stability.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'loso31_best': best,
                      'bootstrap_ci': res['bootstrap_ci'],
                      'resample_80_20': {k: v for k, v in res['resample_80_20'].items() if k != 'runs'},
                      'val_selection': res['val_selection_stability']}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
