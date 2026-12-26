#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_test_oneshot.py — TUEV **预注册一次性 test**（P3，2026-11-14）。

> **test 28,305 窗的第一次也是唯一一次评估**。预注册见
> `notes/preregistration-5datasets-2026-11-14.md` §3 与 v1.5 修订：
> - 配置：**morph224 ⊕ morph2 的等权概率平均**（两个 logreg C=0.5, class_weight=balanced）；
> - 附口径：base_small（base128 .1 / morph224 .45 / morph2 .45），**同一次评估里一并报告**；
> - 训练池：官方 train（286 文件 / 68,270 窗），**不早停、不调参**；
> - test：158 文件 / 28,305 窗，只预测一次；
> - 指标：BA 主，Kappa/wF1/逐类 recall（spsw 单列）；文件级（前缀）bootstrap 95% CI。

用法：uv run --extra science python tools/tuev_test_oneshot.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.pred_io import write_predictions  # noqa: E402

BASE = 'runs/exp143-tuev-biot-rewindow-20261114/features_biot5s.npz'
MORPH = 'runs/exp161-tuev-morph5s-20261114/morph5s.npz'
MORPH2 = 'runs/exp163-tuev-morph2-20261114/morph2.npz'
CLASSES = ['spsw', 'gped', 'pled', 'eyem', 'artf', 'bckg']
LABELS = list(range(1, 7))


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=0.5, class_weight='balanced'))


def align(base_npz, npz, key):
    b = np.load(base_npz); m = np.load(npz)
    b_names = [str(x) for x in b['file_names']]
    m_names = [str(x) for x in m['file_names']]
    m_nwin = dict(zip(m_names, m['nwin']))
    off, m_off = 0, {}
    for name, n in zip(m_names, m['nwin']):
        m_off[name] = off; off += int(n)
    y = b['y'].astype(int); fidx = b['file_idx'].astype(int)
    fsplits = np.array([str(s) for s in b['file_splits']])
    pref = np.array([str(p) for p in b['file_prefixes']])
    X = np.zeros((len(y), m[key].shape[1]), dtype=np.float32)
    for i, name in enumerate(b_names):
        rows = np.where(fidx == i)[0]
        assert int(m_nwin[name]) == len(rows)
        s = m_off[name]
        X[rows] = m[key][s:s + len(rows)]
    return X, y, fidx, fsplits, pref


def metrics(y, p):
    return {'n': int(len(y)), 'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'macro_f1': float(f1_score(y, p, average='macro')),
            'recall_per_class': {c: float(recall_score(y, p, labels=[k], average='macro',
                                                       zero_division=0))
                                 for c, k in zip(CLASSES, LABELS)},
            'confusion': confusion_matrix(y, p, labels=LABELS).tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = np.load(BASE)
    y = d['y'].astype(int); fidx = d['file_idx'].astype(int)
    fsplits = np.array([str(s) for s in d['file_splits']])
    pref = np.array([str(p) for p in d['file_prefixes']])
    Xbase = np.concatenate([d['X_bp80'], d['X_se16'], d['X_slope16'], d['X_tot16']], axis=1)
    Xm, _, _, _, _ = align(BASE, MORPH, 'X_morph')
    Xm2, _, _, _, _ = align(BASE, MORPH2, 'X_morph2')
    ws = fsplits[fidx]
    tr, te = ws == 'train', ws == 'test'
    va = ws == 'val'
    assert tr.sum() + va.sum() + te.sum() == len(y), (tr.sum(), va.sum(), te.sum(), len(y))
    print(f'train {tr.sum()} test {te.sum()} (val {va.sum()} not used)', flush=True)

    probs = {}
    for name, X in (('morph224', Xm), ('morph2', Xm2), ('base128', Xbase)):
        m = clf().fit(X[tr], y[tr])
        probs[name] = m.predict_proba(X[te])
        print(f'{name} fitted/predicted', flush=True)
    classes = np.array([1, 2, 3, 4, 5, 6])
    res = {'protocol': 'TUEV 5 s BIOT/LaBraM protocol; pre-registered v1.5; one-shot test',
           'test_use': '第一次也是唯一一次', 'n_test_windows': int(te.sum()),
           'n_test_files': int(len(np.unique(fidx[te]))), 'reports': {}}
    plans = {
        'primary: morph224⊕morph2 (1:1)': 0.5 * probs['morph224'] + 0.5 * probs['morph2'],
        'secondary: base_small (.1/.45/.45)': (0.1 * probs['base128'] + 0.45 * probs['morph224']
                                               + 0.45 * probs['morph2']),
    }
    for k, prob in plans.items():
        pred = classes[prob.argmax(1)]
        res['reports'][k] = metrics(y[te], pred)
        print(k, 'BA %.4f' % res['reports'][k]['ba'], flush=True)

    # 前缀级 bootstrap（对 test 的 158 个 recording 重采样）
    primary = classes[plans['primary: morph224⊕morph2 (1:1)'].argmax(1)]
    pfiles = np.unique(fidx[te])
    rng = np.random.RandomState(20261114)
    bas = []
    yte = y[te]; fidx_te = fidx[te]
    for _ in range(500):
        pick = rng.choice(pfiles, len(pfiles), replace=True)
        idx = np.concatenate([np.where(fidx_te == f)[0] for f in pick])
        if len(set(yte[idx].tolist())) < 6:
            continue
        bas.append(balanced_accuracy_score(yte[idx], primary[idx]))
    res['bootstrap_ci95'] = {'n_valid': len(bas),
                             'ci': [float(np.percentile(bas, 2.5)),
                                    float(np.percentile(bas, 97.5))]}
    # --- 逐 trial 预测落盘（证据层；不改上面任何指标） ---
    bnames = [str(x) for x in d['file_names']]
    fidx_te = fidx[te]
    seen, wi = {}, np.zeros(len(fidx_te), dtype=int)
    for pos, f in enumerate(fidx_te):
        k = seen.get(int(f), 0)
        wi[pos] = k
        seen[int(f)] = k + 1
    rid = [bnames[int(f)].replace('.edf', '') for f in fidx_te]
    tid = [f'tuev#{rid[i]}/w{wi[i]:05d}' for i in range(len(rid))]
    arms = [dict(name=k.split(':')[0], trial_id=tid, subject_id=rid,
                 recording_id=rid, y_true=y[te],
                 y_pred=classes[prob.argmax(1)], prob=prob,
                 score_kind='probability_predicted_class')
            for k, prob in plans.items()]
    write_predictions(out, arms, script=Path(__file__),
                      inputs=[Path(BASE), Path(MORPH), Path(MORPH2)],
                      classes=[int(c) for c in classes],
                      table={'result': 'tuev_test.json',
                             'arms': [a['name'] for a in arms],
                             'subject_id_source': 'TUEV eval 无患者键；subject_id 记为 recording，聚类单位=文件'})
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'tuev_test.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({'primary': {k: res['reports'][k]['ba'] for k in res['reports']},
                      'ci95': res['bootstrap_ci95'], 'elapsed': res['elapsed_s']},
                     indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
