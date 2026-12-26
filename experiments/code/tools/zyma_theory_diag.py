#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_theory_diag.py — Zyma（NeuroLM 协议）**经典诊断**：dev 内为什么是 .7639，dev→test 差在哪。

只读 `runs/exp149-zyma-dev-optimize-20261114/features_multiscale.npz`（被试 00–30，窗级特征，
31 被试 × 2 文件 × 29 窗 = 1,798 窗），**不读 test 31–35**。诊断（全部非 DL）：

Z1 被试可识别性：在 tan5b（4 s+2 s 切空间）上做 31 类被试分类（LOSO）——chance 1/31。
Z2 几何比：切空间里「跨被试同条件距离」vs「同被试跨条件距离」——rest/task 的差异是否小于被试差异。
Z3 眼状态混杂：rest=闭眼、task=睁眼心算；用 **alpha 相对功率单独** 做 rest/task 分类（LOSO）→
   若单独就能到很高，说明任务标签与「睁眼/闭眼」高度共线。
   再算每个被试的 alpha 对比（task−rest）与逐被试 BA 的秩相关。
Z4 逐被试异质性：LOSO 逐被试 BA 的分布、与「被试号/是否 val」的关系；文件级窗内/窗间准确率。
Z5 dev→val 迁移：train(00–25) 拟合、val(26–30) 评估，逐被试 BA——val 是 dev→test 落差的第一层代理。

用法：`.venv/bin/python tools/zyma_theory_diag.py --out runs/<rid>/diag.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CACHE = Path('runs/exp149-zyma-dev-optimize-20261114/features_multiscale.npz')
NW = 29
TRAIN = list(range(0, 26))
VAL = list(range(26, 31))


def clf(C=3.0, multi=False):
    # lbfgs 对多类默认就是 multinomial（sklearn>=1.7 已移除 multi_class 参数）
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=5000, C=C, class_weight='balanced'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    d = np.load(CACHE)
    names = [str(x) for x in d['file_names']]
    X4, X2, Xr = d['X_tan5_4s'], d['X_tan5_2s'], d['X_bp_rel']
    n = len(X4)
    assert n == len(names) * NW, (n, names)
    subj = np.repeat([int(nm.split('_')[0].replace('Subject', '')) for nm in names], NW)
    cond = np.repeat([int(nm.split('_')[1]) for nm in names], NW)
    y = (cond == 2).astype(int)                 # 1=rest(闭眼), 2=task(睁眼心算)
    file_id = np.repeat(np.arange(len(names)), NW)
    assert n == 1798, n
    out = {'scope': 'Zyma NeuroLM protocol; subjects 00-30 (train+val); test 31-35 NOT loaded',
           'n_windows': int(n), 'n_subjects': int(len(set(subj.tolist())))}
    Xall = np.concatenate([X4, X2, Xr], axis=1)

    # ---- Z1 被试可识别性 ----
    # 注意：LOSO 对「被试身份」不成立（留出被试的类标签在训练集里不存在，永远猜不中）。
    # 正确设计：同一条件（rest / task 各自）内部，用每个文件的前 14 窗训练、后 15 窗测试，
    # 31 类身份分类；chance = 1/31。两条件分开报，避免「睁眼/闭眼」这个更强标签的混杂。
    z1 = {'chance': 1 / len(set(subj.tolist())),
          'note': '闭集身份分类：同一条件内按文件内时间前 14 窗→后 15 窗；相邻窗有 50% hop 重叠，'
                  '属乐观上界（只作“指纹是否存在”的证据）'}
    for cond_name, cond_val in (('rest', 1), ('task', 2)):
        m_file = cond == cond_val
        win_in_file = np.tile(np.arange(NW), len(names))
        tr = m_file & (win_in_file < 14)
        te = m_file & (win_in_file >= 14)
        mdl = clf(3.0).fit(Xall[tr], subj[tr])
        p = mdl.predict(Xall[te])
        z1[cond_name] = {'ba': float(balanced_accuracy_score(subj[te], p)),
                         'n_train': int(tr.sum()), 'n_test': int(te.sum()),
                         'n_classes': int(len(np.unique(subj[tr])))}
    out['z1_subject_id'] = z1
    print('Z1', z1, flush=True)

    # ---- Z2 几何比（切空间均值）----
    mu_sub = {(s, c): X4[(subj == s) & (y == c)].mean(0) for s in sorted(set(subj.tolist()))
              for c in (0, 1)}
    subjs = sorted(set(subj.tolist()))
    within_cond = [np.linalg.norm(mu_sub[(a, c)] - mu_sub[(b, c)])
                   for i, a in enumerate(subjs) for b in subjs[i + 1:] for c in (0, 1)]
    across_cond = [np.linalg.norm(mu_sub[(s, 0)] - mu_sub[(s, 1)]) for s in subjs]
    out['z2_geometry'] = {
        'dist_across_subject_same_condition': float(np.mean(within_cond)),
        'dist_within_subject_across_condition': float(np.mean(across_cond)),
        'ratio': float(np.mean(within_cond) / np.mean(across_cond)),
        'note': 'ratio>1 ⇒ 被试间差异大于 rest/task 差异',
    }
    print('Z2', out['z2_geometry'], flush=True)

    # ---- Z3 眼状态混杂：alpha 单独分类 ----
    alpha_cols = np.arange(19) * 5 + 2          # bp_rel 布局：19 导 × 5 带，第 2 带=alpha
    Xal = Xr[:, alpha_cols]
    pred_a = np.empty(len(y), dtype=int)
    for s in subjs:
        tr, te = subj != s, subj == s
        pred_a[te] = clf(1.0).fit(Xal[tr], y[tr]).predict(Xal[te])
    ba_alpha = float(balanced_accuracy_score(y, pred_a))
    contrast = {str(s): float(Xal[(subj == s) & (y == 1)].mean() - Xal[(subj == s) & (y == 0)].mean())
                for s in subjs}
    # 逐被试 BA（完整模型 LOSO，仅 train 26 被试聚合）
    pred_full = np.empty(len(y), dtype=int)
    for s in TRAIN:
        tr, te = subj != s, subj == s
        pred_full[te] = clf(3.0).fit(Xall[tr], y[tr]).predict(Xall[te])
    subj_ba = {str(s): float(balanced_accuracy_score(y[subj == s], pred_full[subj == s])) for s in TRAIN}
    rho, p = spearmanr([contrast[str(s)] for s in TRAIN], [subj_ba[str(s)] for s in TRAIN])
    out['z3_eye_state'] = {
        'alpha_only_loso_ba_rest_vs_task': ba_alpha,
        'alpha_contrast_task_minus_rest_mean': float(np.mean(list(contrast.values()))),
        'alpha_contrast_per_subject': contrast,
        'spearman_alpha_contrast_vs_subject_ba': {'rho': float(rho), 'p': float(p),
                                                  'n': len(TRAIN)},
        'note': 'rest=闭眼/task=睁眼；alpha 单独已高 ⇒ 任务与眼状态共线，任何提升都要先声明这一混杂',
    }
    print('Z3', {k: out['z3_eye_state'][k] for k in
                 ('alpha_only_loso_ba_rest_vs_task', 'spearman_alpha_contrast_vs_subject_ba')}, flush=True)

    # ---- Z4 逐被试异质性 + 文件级 ----
    file_ba = {names[fi]: float(balanced_accuracy_score(y[file_id == fi], pred_full[file_id == fi]))
               for fi in np.unique(file_id) if subj[file_id == fi][0] in TRAIN}
    out['z4_heterogeneity'] = {
        'subject_ba_train26': subj_ba,
        'mean': float(np.mean(list(subj_ba.values()))),
        'sd': float(np.std(list(subj_ba.values()))),
        'min': float(np.min(list(subj_ba.values()))),
        'max': float(np.max(list(subj_ba.values()))),
        'n_ge_090': int(np.sum(np.array(list(subj_ba.values())) >= 0.9)),
        'file_ba': file_ba,
        'file_ba_sd': float(np.std(list(file_ba.values()))),
        'note': '被试级 sd 是 dev→test 落差的方差来源；test 只有 5 被试，均值对其极敏感',
    }
    print('Z4 mean/sd', out['z4_heterogeneity']['mean'], out['z4_heterogeneity']['sd'], flush=True)

    # ---- Z5 dev→val 迁移 ----
    tr = np.isin(subj, TRAIN)
    m = clf(3.0).fit(Xall[tr], y[tr])
    val_ba = {}
    for s in VAL:
        te = subj == s
        val_ba[str(s)] = float(balanced_accuracy_score(y[te], m.predict(Xall[te])))
    out['z5_val_transfer'] = {
        'val_ba_pooled': float(balanced_accuracy_score(y[np.isin(subj, VAL)],
                                                       m.predict(Xall[~tr]))),
        'val_ba_per_subject': val_ba,
        'mean_train_loso_vs_val_gap': float(np.mean(list(subj_ba.values())) -
                                            balanced_accuracy_score(y[np.isin(subj, VAL)],
                                                                    m.predict(Xall[~tr]))),
        'note': 'val 是 dev→test 落差的第一层代理（同协议、不同被试）',
    }
    print('Z5', out['z5_val_transfer']['val_ba_pooled'], val_ba, flush=True)

    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
