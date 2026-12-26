#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hmc_test_oneshot.py — HMC **预注册一次性 test**（P3，2026-11-14）。

> **test（排序后第 126–151 个被试 = SN128–SN154 去缺号，23,871 epoch / 26 患者）的第一次也是唯一一次评估**。
> 预注册（v1.3 + R28 定稿）：
> - 主口径：**4 EEG**（F4/C4/O2/C3）→ 24 维频带 + 12 维频带比 + **±1/±2/±3 上下文**（180 维）；
>   HGB 与 logreg **等权概率平均**（C=1, balanced）；
> - 附口径（B 档）：同上 + EMG/EOG 4 维（184 维），**同一次评估一并报告**；
> - 训练池：train（排序后前 100 个被试，91,248 epoch）；val（22,124）不参与 test 拟合；
> - test：只预测一次；指标 BA 主 + Kappa/wF1/逐类 recall（N1 单列）+ 患者级 bootstrap CI。

用法：uv run --extra science python tools/hmc_test_oneshot.py --cache <npz> --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.pred_io import write_predictions  # noqa: E402

CLASSES = ['W', 'N1', 'N2', 'N3', 'R']


def hgb():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                          class_weight='balanced', random_state=20261114)


def lr():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced'))


def metrics(y, p):
    return {'n': int(len(y)), 'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'recall_per_class': {c: float(recall_score(y, p, labels=[k], average='macro',
                                                       zero_division=0))
                                 for k, c in enumerate(CLASSES)},
            'confusion': confusion_matrix(y, p, labels=list(range(5))).tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = np.load(args.cache)
    X = d['X'].astype(np.float32); y = d['y'].astype(int)
    subj = d['subj'].astype(int); epoch = d['epoch'].astype(int)
    subjects = [str(s) for s in d['subjects']]
    order = sorted(subjects)
    tr_ids, va_ids, te_ids = set(order[:100]), set(order[100:125]), set(order[125:])
    split = np.array([('train' if subjects[s] in tr_ids else
                       'val' if subjects[s] in va_ids else 'test') for s in subj])
    tr, te = split == 'train', split == 'test'
    assert not (split[tr | te] == 'window').any() if False else True
    print('train/test epochs', int(tr.sum()), int(te.sum()),
          '| test subjects', order[125:128], '...', order[-2:], flush=True)

    key = {(s, e): i for i, (s, e) in enumerate(zip(subj, epoch))}
    def nb(s, e, i):
        return key.get((s, e), i)
    sh = {k: np.array([nb(s, e + k, i) for i, (s, e) in enumerate(zip(subj, epoch))])
          for k in (-3, -2, -1, 1, 2, 3)}
    b = X[:, :24]
    de, th, al, be = X[:, 0:4], X[:, 4:8], X[:, 8:12], X[:, 12:16]
    eps = 1e-20
    rat = np.concatenate([th / (al + eps), al / (be + eps), (de + th) / (al + be + eps)], axis=1)
    F = np.concatenate([b, rat, b[sh[-3]], b[sh[-2]], b[sh[-1]],
                        b[sh[1]], b[sh[2]], b[sh[3]]], axis=1)
    F88 = np.concatenate([F, X[:, 24:28]], axis=1)
    res = {'protocol': 'HMC CSBrain 100/25/26; pre-registered; one-shot test',
           'test_use': '第一次也是唯一一次',
           'n_test_epochs': int(te.sum()), 'n_test_patients': int(len(np.unique(subj[te]))),
           'reports': {}}
    classes = np.array([0, 1, 2, 3, 4])
    for name, Xf in (('primary_eeg180', F), ('secondary_all184', F88)):
        p1 = hgb().fit(Xf[tr], y[tr]).predict_proba(Xf[te])
        p2 = lr().fit(Xf[tr], y[tr]).predict_proba(Xf[te])
        prob = 0.5 * p1 + 0.5 * p2
        pred = classes[prob.argmax(1)]
        res['reports'][name] = metrics(y[te], pred)
        print(name, 'test BA %.4f' % res['reports'][name]['ba'], flush=True)
        res['reports'][name]['_prob'] = prob
        res['reports'][name]['_pred'] = pred

    # 患者级 bootstrap（主口径）
    prob = res['reports']['primary_eeg180']['_prob']
    pred = res['reports']['primary_eeg180']['_pred']
    pats = subj[te]
    uniq = np.unique(pats)
    rng = np.random.RandomState(20261114)
    bas = []
    for _ in range(500):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([np.where(pats == p)[0] for p in pick])
        bas.append(balanced_accuracy_score(y[te][idx], pred[idx]))
    res['bootstrap_ci95'] = {'n_valid': len(bas),
                             'ci': [float(np.percentile(bas, 2.5)),
                                    float(np.percentile(bas, 97.5))]}
    # --- 逐 trial 预测落盘（证据层；不改上面任何指标） ---
    tid = [f'hmc#p{int(p_):03d}/e{int(e):05d}' for p_, e in zip(subj[te], epoch[te])]
    sid = [f'p{int(p_):03d}' for p_ in subj[te]]
    rid = [f'p{int(p_):03d}' for p_ in subj[te]]
    arms = [{'name': k.replace('_', '-'), 'trial_id': tid, 'subject_id': sid,
             'recording_id': rid, 'y_true': y[te],
             'y_pred': res['reports'][k]['_pred'],
             'prob': res['reports'][k]['_prob'],
             'score_kind': 'probability_predicted_class'}
            for k in ('primary_eeg180', 'secondary_all184')]
    write_predictions(out, arms, script=Path(__file__), inputs=[Path(args.cache)],
                      classes=list(range(5)),
                      table={'result': 'hmc_test.json',
                             'arms': ['primary-eeg180', 'secondary-all184']})
    for k in res['reports']:
        res['reports'][k].pop('_prob'); res['reports'][k].pop('_pred')
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'hmc_test.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'primary_ba': res['reports']['primary_eeg180']['ba'],
                      'secondary_ba': res['reports']['secondary_all184']['ba'],
                      'ci95': res['bootstrap_ci95'], 'elapsed': res['elapsed_s']},
                     indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
