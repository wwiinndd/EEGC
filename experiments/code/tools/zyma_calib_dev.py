#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_calib_dev.py — Zyma **逐被试校准**（非 DL，dev-only，长期 goal 第 5 轮）。

基线（exp149/exp181）：多尺度切空间 + 相对功率 + logreg(C=3) → train LOSO-26 窗级 **.7639**、文件 .8462、val .7379。
诊断（exp186）：被试可识别性 1.00、跨被试/条件几何比 1.497、逐被试 sd .1444 → 被试 offset 是主尺度。
已知 transductive 上限：被试内 z → 窗级 **.8402**（exp160，单列参考）。

固定配置（各报一次，不做网格）：
  1. `base`：原始特征 + logreg(C=3)（复现 .7639；零样本）；
  2. `global_std`：train 全体均值/方差标准化（非 transductive，零样本对照）；
  3. `subj_z`：**被试内 z**（每个被试在自身全部 58 窗上 z 化，transductive）；
  4. `subj_center`：只减**被试均值**、保留全局尺度（transductive，消 offset 不消方差）；
  5. `subj_z_rank50`：subj_z + **逐被试分数中位数阈值**（每个被试 29 rest / 29 task 是协议设计，
     先验 50/50；纯无标签校准，transductive）；
  6. `base_rank50`：不改特征、只把 base 概率按被试中位数阈值（transductive）。

评估：train LOSO-26（窗级 BA 主）+ 文件级 BA + **逐被试 BA 的 mean/sd**（方差下降才算提升）；
val（26–30）只报不选；test 31–35 **不加载**。

用法：`.venv/bin/python tools/zyma_calib_dev.py --out runs/<rid>/calib.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
CACHE = Path('runs/exp149-zyma-dev-optimize-20261114/features_multiscale.npz')
NW = 29
TRAIN = list(range(0, 26))
VAL = list(range(26, 31))


def clf(C=3.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=5000, C=C, class_weight='balanced'))


def metrics(prob, y, owner, file_ids):
    p = (prob > .5).astype(int)
    per_subj = {int(s): float(balanced_accuracy_score(y[owner == s], p[owner == s]))
                for s in np.unique(owner)}
    fp = np.array([prob[file_ids == fi].mean() for fi in np.unique(file_ids)])
    fy = np.array([y[file_ids == fi][0] for fi in np.unique(file_ids)])
    vals = np.array(list(per_subj.values()))
    return {'window_ba': float(balanced_accuracy_score(y, p)),
            'window_auc': float(roc_auc_score(y, prob)),
            'file_ba': float(balanced_accuracy_score(fy, (fp > .5).astype(int))),
            'file_kappa': float(cohen_kappa_score(fy, (fp > .5).astype(int))),
            'per_subject': per_subj,
            'per_subject_mean': float(vals.mean()), 'per_subject_sd': float(vals.std()),
            'per_subject_min': float(vals.min()), 'per_subject_max': float(vals.max())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    d = np.load(CACHE)
    names = [str(x) for x in d['file_names']]
    X = np.concatenate([d['X_tan5_4s'], d['X_tan5_2s'], d['X_bp_rel']], 1)
    n = len(X)
    assert n == len(names) * NW
    subj = np.repeat([int(nm.split('_')[0].replace('Subject', '')) for nm in names], NW)
    cond = np.repeat([int(nm.split('_')[1]) for nm in names], NW)
    y = (cond == 2).astype(int)
    file_id = np.repeat(np.arange(len(names)), NW)
    trm = np.isin(subj, TRAIN)
    vam = np.isin(subj, VAL)
    res = {'scope': 'Zyma NeuroLM protocol; subjects 00-30 (train+val); test 31-35 NOT loaded',
           'feature': 'tan5_4s(950)+tan5_2s(950)+bp_rel(95) = 1995', 'configs': {}}

    def subj_z(Xm):
        out = Xm.copy()
        for s in np.unique(subj):
            m = subj == s
            out[m] = (Xm[m] - Xm[m].mean(0)) / (Xm[m].std(0) + 1e-9)
        return out

    def subj_center(Xm):
        out = Xm.copy()
        for s in np.unique(subj):
            m = subj == s
            out[m] = Xm[m] - Xm[m].mean(0)
        return out

    def loso_prob(Xuse):
        prob = np.zeros(len(y))
        for s in TRAIN:
            te = subj == s
            tr = trm & ~te
            m = clf(3.0).fit(Xuse[tr], y[tr])
            prob[te] = m.predict_proba(Xuse[te])[:, 1]
        return prob

    def val_prob(Xuse):
        m = clf(3.0).fit(Xuse[trm], y[trm])
        return m.predict_proba(Xuse[vam])[:, 1]

    def rank50(prob, groups):
        p = prob.copy()
        for s in np.unique(groups):
            m = groups == s
            thr = np.median(prob[m])
            p[m] = np.where(prob[m] > thr, 1.0, 0.0) * 0.9 + 0.05
        return p

    def report(name, prob, prob_val, transductive, note=''):
        r = metrics(prob[trm], y[trm], subj[trm], file_id[trm])
        r['val_window_ba'] = float(balanced_accuracy_score(y[vam], (prob_val > .5).astype(int)))
        r['transductive'] = transductive
        r['note'] = note
        res['configs'][name] = r
        print(f'{name}: window {r["window_ba"]:.4f} file {r["file_ba"]:.4f} '
              f'subj mean {r["per_subject_mean"]:.4f} sd {r["per_subject_sd"]:.4f} '
              f'val {r["val_window_ba"]:.4f}', flush=True)

    # 1 base
    p0 = loso_prob(X)
    report('base', p0, val_prob(X), False, '复现基线')
    # 2 global std（零样本）
    mu, sd = X[trm].mean(0), X[trm].std(0) + 1e-9
    Xg = (X - mu) / sd
    report('global_std', loso_prob(Xg), val_prob(Xg), False, 'train 统计标准化')
    # 3 subject z（transductive）
    Xz = subj_z(X)
    pz = loso_prob(Xz)
    report('subj_z', pz, val_prob(Xz), True, '被试内 z')
    # 4 subject center（transductive）
    Xc = subj_center(X)
    report('subj_center', loso_prob(Xc), val_prob(Xc), True, '只减被试均值')
    # 5 subj_z + 逐被试 rank50（transductive，协议先验 29/29）
    pz50 = rank50(pz, subj)
    vz = val_prob(Xz)
    vz50 = rank50(vz, subj[vam])
    report('subj_z_rank50', pz50, vz50, True, '被试内 z + 逐被试中位数阈值（29/29 协议先验）')
    # 6 base + rank50
    report('base_rank50', rank50(p0, subj), rank50(val_prob(X), subj[vam]), True,
           '不改特征、只做逐被试分数校准')

    res['elapsed_s'] = round(time.time() - t0, 1)
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', p, '| elapsed', res['elapsed_s'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
