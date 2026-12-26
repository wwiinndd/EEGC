#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_test_calib.py — Zyma **新协议一次性 test**（逐被试校准，transductive，预注册 v1）。

预注册：[`notes/preregistration-zyma-calib-2026-11-14.md`]，机读 `runs/<rid>/prereg.json`。
**一次运行出全部数字，不做任何 test 侧调整。**

协议：
  1. train 00–25（52 文件 / 1,508 窗）/ test 31–35（10 文件 / 290 窗）；val 不用；
  2. 特征 = 4 s 切空间 950 + 2 s 切空间 950 + 相对功率 95（exp149 train 缓存 + exp172 test 缓存）；
  3. 逐被试中心化（每个被试的 58 窗减自身均值；train/test 各自，无标签）；
  4. logreg(C=3, balanced) + StandardScaler（在 train 上拟合）；
  5. secondary：被试内 z（均值+标准差）同分类器；
  6. 指标：窗级 BA 主 + AUC/文件级 BA/Kappa/逐被试 BA + 窗级与被试级 bootstrap CI。

用法：
  .venv/bin/python tools/zyma_test_calib.py --prereg <prereg.json> --out <json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.pred_io import write_predictions  # noqa: E402
TRAIN_CACHE = Path('runs/exp149-zyma-dev-optimize-20261114/features_multiscale.npz')
TEST_CACHE = Path('runs/exp172-zyma-test-oneshot-20261114/features_test.npz')
NW = 29


def clf(C=3.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=5000, C=C, class_weight='balanced'))


def load_split():
    d = np.load(TRAIN_CACHE)
    names = [str(x) for x in d['file_names']]
    X = np.concatenate([d['X_tan5_4s'], d['X_tan5_2s'], d['X_bp_rel']], 1)
    subj = np.repeat([int(nm.split('_')[0].replace('Subject', '')) for nm in names], NW)
    cond = np.repeat([int(nm.split('_')[1]) for nm in names], NW)
    y = (cond == 2).astype(int)
    tr = np.isin(subj, list(range(0, 26)))
    t = np.load(TEST_CACHE)
    tnames = [str(x) for x in t['file_names']]
    Xt = np.concatenate([t['X_tan5_4s'], t['X_tan5_2s'], t['X_bp_rel']], 1)
    tsubj = np.repeat([int(nm.split('_')[0].replace('Subject', '')) for nm in tnames], NW)
    tcond = np.repeat([int(nm.split('_')[1]) for nm in tnames], NW)
    yt = (tcond == 2).astype(int)
    return X[tr], y[tr], subj[tr], Xt, yt, tsubj, tnames


def center(X, groups):
    out = X.copy()
    for s in np.unique(groups):
        m = groups == s
        out[m] = X[m] - X[m].mean(0)
    return out


def zscore_subj(X, groups):
    out = X.copy()
    for s in np.unique(groups):
        m = groups == s
        out[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-9)
    return out


def evaluate(prob, y, subj, file_names):
    p = (prob > .5).astype(int)
    file_ids = np.repeat(np.arange(len(file_names)), NW)
    fp = np.array([prob[file_ids == fi].mean() for fi in range(len(file_names))])
    fy = np.array([y[file_ids == fi][0] for fi in range(len(file_names))])
    r = {'window_ba': float(balanced_accuracy_score(y, p)),
         'window_auc': float(roc_auc_score(y, prob)),
         'file_ba': float(balanced_accuracy_score(fy, (fp > .5).astype(int))),
         'file_kappa': float(cohen_kappa_score(fy, (fp > .5).astype(int))),
         'per_file': {nm: float(fp[i]) for i, nm in enumerate(file_names)},
         'per_subject_ba': {int(s): float(balanced_accuracy_score(y[subj == s], p[subj == s]))
                            for s in np.unique(subj)}}
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--prereg', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    prereg_path = Path(args.prereg)
    prereg = json.loads(prereg_path.read_text(encoding='utf-8'))
    sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    assert prereg['calibration']['type'] == 'per_subject_center'
    assert prereg['classifier']['C'] == 3.0
    X, y, subj, Xt, yt, tsubj, tnames = load_split()
    assert X.shape[0] == 1508 and Xt.shape[0] == 290, (X.shape, Xt.shape)
    print(f'train {X.shape[0]} test {Xt.shape[0]} windows', flush=True)

    res = {'schema': 'zyma_test_calib/v1', 'prereg': str(prereg_path), 'prereg_sha256': sha,
           'transductive': True, 'test_usage': prereg['test_usage']}

    Xc, Xtc = center(X, subj), center(Xt, tsubj)
    m = clf(3.0).fit(Xc, y)
    pt = m.predict_proba(Xtc)[:, 1]
    res['primary_subj_center'] = evaluate(pt, yt, tsubj, tnames)

    Xz, Xtz = zscore_subj(X, subj), zscore_subj(Xt, tsubj)
    mz = clf(3.0).fit(Xz, y)
    ptz = mz.predict_proba(Xtz)[:, 1]
    res['secondary_subj_z'] = evaluate(ptz, yt, tsubj, tnames)

    # bootstrap CI
    rng = np.random.default_rng(prereg['metrics']['bootstrap']['seed'])
    bs = []
    for _ in range(prereg['metrics']['bootstrap']['n']):
        idx = rng.integers(0, len(yt), len(yt))
        bs.append(balanced_accuracy_score(yt[idx], (pt[idx] > .5).astype(int)))
    res['primary_subj_center']['ci95_window_bootstrap'] = [float(np.percentile(bs, 2.5)),
                                                            float(np.percentile(bs, 97.5))]
    subs = np.unique(tsubj)
    sub_bs = []
    for _ in range(2000):
        pick = rng.choice(subs, len(subs), replace=True)
        idx = np.concatenate([np.where(tsubj == s)[0] for s in pick])
        sub_bs.append(balanced_accuracy_score(yt[idx], (pt[idx] > .5).astype(int)))
    res['primary_subj_center']['subject_bootstrap_range'] = [float(np.percentile(sub_bs, 2.5)),
                                                             float(np.percentile(sub_bs, 97.5))]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    # --- 逐 trial 预测落盘（证据层；不改上面任何指标） ---
    file_ids = np.repeat(np.arange(len(tnames)), NW)
    tid = [f'zyma#{tnames[f]}/w{j:04d}'
           for f, j in zip(file_ids, np.arange(len(yt)) - file_ids * NW)]
    sid = [f'sub-{int(s_):02d}' for s_ in tsubj]
    rid = [str(tnames[f]) for f in file_ids]
    arms = [{'name': name, 'trial_id': tid, 'subject_id': sid, 'recording_id': rid,
             'y_true': yt, 'y_pred': (pw > .5).astype(int),
             'prob': np.stack([1 - pw, pw], 1), 'score_kind': 'probability_pos'}
            for name, pw in (('primary_subj_center', pt), ('secondary_subj_z', ptz))]
    write_predictions(out.parent, arms, script=Path(__file__),
                      inputs=[TRAIN_CACHE, prereg_path], classes=[0, 1],
                      table={'result': out.name, 'arms': ['primary_subj_center', 'secondary_subj_z'],
                             'transductive': '逐被试中心化用 test 无标签窗；标签只用于最终评估'})
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'primary': {k: res['primary_subj_center'][k] for k in
                                  ('window_ba', 'window_auc', 'file_ba', 'file_kappa',
                                   'ci95_window_bootstrap', 'subject_bootstrap_range')},
                      'secondary_subj_z': {k: res['secondary_subj_z'][k] for k in
                                           ('window_ba', 'window_auc', 'file_ba')},
                      'per_subject': res['primary_subj_center']['per_subject_ba']}, indent=1), flush=True)
    print('wrote', out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
