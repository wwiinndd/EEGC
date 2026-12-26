#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_test_oneshot.py — BCIC-IV-2a **预注册一次性 test**（P3，2026-11-14）。

> **test A08–A09（1,152 trial，2 被试）的第一次也是唯一一次评估**。
> 预注册（§1 + v1.4）：
> - 配置：**CSP(8–30 Hz) + logvar + RBF-SVM（C=2）**，在 train A01–A05 上拟合（2,784 trial），**不调参**；
> - **主口径不用 EA**（零样本）；附：**EA 变体（transductive）**单列，不得与零样本并列；
> - test：A08–A09，只预测一次；BA 主 + Kappa/wF1/逐类 recall + trial 级 bootstrap CI。

用法：uv run --extra science python tools/bcic2a_test_oneshot.py --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh as sp_eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bcic2a_csbrain_protocol import CLASSES, TEST, TRAIN, block_cov, load, preprocess, tangent  # noqa: E402
from tools.pred_io import write_predictions  # noqa: E402


def clf():
    return make_pipeline(StandardScaler(), SVC(kernel='rbf', C=2.0, gamma='scale',
                                               class_weight='balanced', probability=True,
                                               random_state=20261113))


def band(X, lo, hi):
    return sosfiltfilt(butter(4, [lo, hi], btype='bandpass', fs=200.0, output='sos'), X, axis=-1)


def csp_filters(X, y, comps=4):
    z = X - X.mean(axis=-1, keepdims=True)
    out = []
    for c in range(4):
        cls, oth = np.where(y == c)[0], np.where(y != c)[0]
        Cc = np.einsum('nct,ndt->cd', z[cls], z[cls]) / (z.shape[2] - 1) / len(cls)
        Co = np.einsum('nct,ndt->cd', z[oth], z[oth]) / (z.shape[2] - 1) / len(oth)
        ev, V = sp_eigh(Cc, Cc + Co)
        order = np.argsort(ev)[::-1]
        k = max(1, comps // 2)
        out.append(V[:, order[:k]]); out.append(V[:, order[-k:]])
    return out


def csp_feat(X, filters):
    cols = []
    for W in filters:
        p = np.einsum('ck,nct->nkt', W, X)
        cols.append(np.log(np.maximum(p.var(axis=-1), 1e-12)))
    return np.concatenate(cols, axis=1)


def ea_whiten_session(X, sess):
    out = X.copy()
    for s in sorted(set(sess.tolist())):
        idx = np.where(sess == s)[0]
        C = np.zeros((X.shape[1], X.shape[1]))
        for i in idx:
            z = X[i] - X[i].mean(axis=-1, keepdims=True)
            C += z @ z.T / z.shape[1]
        C /= len(idx)
        C += 1e-6 * np.eye(C.shape[0])
        w, V = np.linalg.eigh(C)
        Wm = V @ np.diag(1.0 / np.sqrt(np.maximum(w, 1e-9))) @ V.T
        out[idx] = np.einsum('ck,nkt->nct', Wm, X[idx])
    return out


def metrics(y, p):
    return {'n': int(len(y)), 'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'recall_per_class': {c: float(recall_score(y, p, labels=[k], average='macro',
                                                       zero_division=0))
                                 for k, c in enumerate(CLASSES)},
            'confusion': confusion_matrix(y, p, labels=list(range(4))).tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # 注意：一次性 test 需要 test 被试，但 load() 默认只保留 train+val；这里重载全量后手工切分
    import tools.bcic2a_csbrain_protocol as base
    X = np.load(base.BASE / 'X.npy').astype(np.float64)
    y = np.load(base.BASE / 'labels.npy')
    import csv
    with open(base.BASE / 'meta.csv') as f:
        rows = list(csv.DictReader(f))
    subj = np.array([r['subject'] for r in rows])
    sess = np.array([r['session'] for r in rows])
    run = np.array([r['run'] for r in rows])
    keep = np.array([(s, ss, rr) not in base.DROP for s, ss, rr in zip(subj, sess, run)])
    yv = np.array([CLASSES.index(v) for v in y])
    X, yv, subj, sess, run = X[keep], yv[keep], subj[keep], sess[keep], run[keep]
    tr = np.isin(subj, TRAIN)
    te = np.isin(subj, TEST)
    print(f'train {tr.sum()} test {te.sum()} (subjects {sorted(set(subj[te]))})', flush=True)
    Xp = preprocess(X)
    sig = band(Xp, 8, 30)

    res = {'protocol': 'BCIC-IV-2a CSBrain/CBraMod protocol; pre-registered v1.4; one-shot test',
           'test_use': '第一次也是唯一一次', 'n_train': int(tr.sum()), 'n_test': int(te.sum()),
           'reports': {}}

    # 主口径：无 EA
    filt = csp_filters(sig[tr], yv[tr], comps=4)
    Ftr, Fte = csp_feat(sig[tr], filt), csp_feat(sig[te], filt)
    m = clf().fit(Ftr, yv[tr])
    pred = m.predict(Fte)
    res['reports']['primary_noEA'] = metrics(yv[te], pred)
    print('primary_noEA BA %.4f' % res['reports']['primary_noEA']['ba'], flush=True)

    # 附口径：EA（transductive，无标签归一化）
    sig_ea = band(ea_whiten_session(Xp, sess), 8, 30)
    filt_ea = csp_filters(sig_ea[tr], yv[tr], comps=4)
    Ftr_ea, Fte_ea = csp_feat(sig_ea[tr], filt_ea), csp_feat(sig_ea[te], filt_ea)
    m_ea = clf().fit(Ftr_ea, yv[tr])
    pred_ea = m_ea.predict(Fte_ea)
    res['reports']['EA_transductive'] = metrics(yv[te], pred_ea)
    res['reports']['EA_transductive']['transductive'] = True
    print('EA_transductive BA %.4f' % res['reports']['EA_transductive']['ba'], flush=True)

    # trial 级 bootstrap（主口径）
    rng = np.random.RandomState(20261114)
    bas = []
    for _ in range(2000):
        idx = rng.randint(0, int(te.sum()), int(te.sum()))
        if len(set(yv[te][idx].tolist())) < 4:
            continue
        bas.append(balanced_accuracy_score(yv[te][idx], pred[idx]))
    res['bootstrap_ci95'] = {'n_valid': len(bas),
                             'ci': [float(np.percentile(bas, 2.5)),
                                    float(np.percentile(bas, 97.5))]}
    # --- 逐 trial 预测落盘（证据层；不改上面任何指标） ---
    seen, ti = {}, np.zeros(int(te.sum()), dtype=int)
    for pos, key in enumerate(zip(subj[te], sess[te], run[te])):
        k = seen.get(key, 0)
        ti[pos] = k
        seen[key] = k + 1
    tid = [f'bcic#A{sc[0]}/s{sess_}/r{run_}/t{ti[i]:03d}'
           for i, (sc, sess_, run_) in enumerate(zip(subj[te], sess[te], run[te]))]
    sid = [f'A{sc}' for sc in subj[te]]
    rid = [f'A{sc}/s{sess_}' for sc, sess_ in zip(subj[te], sess[te])]
    arms = [
        {'name': 'primary_noEA', 'trial_id': tid, 'subject_id': sid, 'recording_id': rid,
         'y_true': yv[te], 'y_pred': pred, 'prob': m.predict_proba(Fte),
         'score_kind': 'probability_predicted_class'},
        {'name': 'EA_transductive', 'trial_id': tid, 'subject_id': sid, 'recording_id': rid,
         'y_true': yv[te], 'y_pred': pred_ea, 'prob': m_ea.predict_proba(Fte_ea),
         'score_kind': 'probability_predicted_class'},
    ]
    write_predictions(out, arms, script=Path(__file__),
                      inputs=[Path(base.BASE / 'X.npy'), Path(base.BASE / 'labels.npy'),
                              Path(base.BASE / 'meta.csv')],
                      classes=list(range(4)),
                      table={'result': 'bcic_test.json',
                             'arms': ['primary_noEA', 'EA_transductive'],
                             'note': 'EA_transductive 用了 test 无标签数据（预注册内声明）'})
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'bcic_test.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
