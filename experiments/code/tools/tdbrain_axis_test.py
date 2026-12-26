#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tdbrain_axis_test.py — TDBrain 的 .85 到底是「MDD vs healthy」还是「有病 vs 健康」？

用 exp116 已缓存的 1036 例特征（bp130 + 5 频带协方差）：
1. 只用 MDD vs HEALTHY（490）训练 tan5_bp logreg05（refs 只在训练组内估）；
2. 预测 OTHER 诊断组（546 例，既非 MDD 也非 HEALTHY）：看有多大比例被判成 MDD；
3. 反之：只用 MDD vs non-MDD（1036）训练后，看 HEALTHY 子集被判 non-MDD 的比例。

如果 (2) 的比例很高，说明模型学的是「有病 vs 健康」轴，而不是 MDD 特异的生物标记。
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from tools.tdbrain_riemann import riemann_mean, tangent_feats  # noqa: E402

BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']


def feats(X, covs, idx_train, idx_apply):
    refs = {b: riemann_mean(covs[b][idx_train]) for b in BANDS}
    A = np.concatenate([tangent_feats(covs[b][idx_train], refs[b]) for b in BANDS] + [X[idx_train]], 1)
    B = np.concatenate([tangent_feats(covs[b][idx_apply], refs[b]) for b in BANDS] + [X[idx_apply]], 1)
    return A, B


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='runs/exp116-tdbrain-official-20261113/features.npz')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    d = np.load(args.features)
    ids, y = d['ids'], d['y']
    bp = d['bp']
    covs = {b: d[b].astype(np.float64) for b in BANDS}
    rows = {r['TDBRAIN_ID']: r for r in csv.DictReader(open('data/imports/tdbrain/participants.csv', encoding='utf-8'))}
    ind = np.array([rows[i]['indication'].strip().upper() for i in ids])
    grp = np.where(ind == 'HEALTHY', 'HEALTHY', np.where(ind == 'MDD', 'MDD', 'OTHER'))
    print({g: int((grp == g).sum()) for g in ('MDD', 'HEALTHY', 'OTHER')}, flush=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # A) MDD vs HEALTHY 训练 → 预测 OTHER
    tr = np.where((grp == 'MDD') | (grp == 'HEALTHY'))[0]
    oth = np.where(grp == 'OTHER')[0]
    ytr = (grp[tr] == 'MDD').astype(int)
    A, B = feats(bp, covs, tr, oth)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=0.5))
    m.fit(A, ytr)
    p_other = m.predict_proba(B)[:, 1]
    # 同训练集 OOF 作为参照
    from sklearn.model_selection import StratifiedKFold
    oof = np.zeros(len(tr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=20261113).split(A, ytr):
        mm = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=0.5))
        mm.fit(A[a], ytr[a]); oof[b] = mm.predict_proba(A[b])[:, 1]
    res_a = {'train_ba': float(balanced_accuracy_score(ytr, (oof >= .5).astype(int))),
             'other_pred_mdd_frac': float((p_other >= .5).mean()),
             'other_mean_p_mdd': float(p_other.mean()),
             'other_frac_high_0.7': float((p_other >= .7).mean())}

    # B) MDD vs non-MDD 训练 → HEALTHY 被判 non-MDD 的比例
    yb = y.astype(int)
    Ah = np.concatenate([bp, ], 0)  # placeholder
    # 用同一 tan5_bp 表示：refs 在全 1036 上估（仅用于对照，不影响结论方向）
    refs = {b: riemann_mean(covs[b]) for b in BANDS}
    Z = np.concatenate([tangent_feats(covs[b], refs[b]) for b in BANDS] + [bp], 1)
    m2 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0))
    m2.fit(Z, yb)
    p_mdd = m2.predict_proba(Z)[:, 1]
    healthy = grp == 'HEALTHY'
    res_b = {'healthy_pred_nonmdd_frac': float((p_mdd[healthy] < .5).mean()),
             'mdd_pred_mdd_frac': float((p_mdd[grp == 'MDD'] >= .5).mean()),
             'other_pred_mdd_frac': float((p_mdd[grp == 'OTHER'] >= .5).mean())}
    outd = {'schema': 'tdbrain_axis_test/v1', 'a_train_mdd_vs_healthy': res_a, 'b_train_mdd_vs_nonmdd': res_b,
            'note': 'A: trained on MDD vs HEALTHY, applied to OTHER diagnoses; B: trained on MDD vs non-MDD, applied by subgroup. B uses refs fit on all 1036 (descriptive only).'}
    (out / 'axis_test.json').write_text(json.dumps(outd, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(outd, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
