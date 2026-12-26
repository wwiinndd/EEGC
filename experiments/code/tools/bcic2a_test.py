#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_test.py — BCIC-IV-2a **一次性 test（sub07–09）** 评估（预注册协议）。

## 预注册（在跑之前写死）

1. **选择**：只用 dev sub01–06。5 个 plan（csp_lda / csp_logreg / csp_r4_logreg / tangent_lda /
   tangent_logreg）在 dev 上做 3 折 GroupKFold（按被试）取平均 BA，选 **top-3**；
2. **拟合**：top-3 各自在**全部 dev** 上重训，对 test 输出概率后**平均**（soft voting）取 argmax；
3. **PRIMARY**：test = sub07–09 全部 trial；**SECONDARY（预先声明）**：sub08–09 子集，
   用于与 CSBrain/REVE（他们的 test 是 sub08–09）做协议对齐；
4. **不调参**：test 不参与任何选择/权重/阈值；EA 为无标签、按 session 的逐被试对齐（transductive）；
5. 指标：BA / Kappa / wF1 / macro-F1 / 逐类 recall / 混淆矩阵 / 逐被试 BA。
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'pipelines'))
from tools.bcic2a_rf import load, bandpower_trials, r_scores  # noqa: E402
from tools.bcic2a_opt3 import ea, csp_band  # noqa: E402
from pipelines.primitives import bandpass_epochs  # noqa: E402

FS = 250.0; DEV = [1, 2, 3, 4, 5, 6]; TEST = [7, 8, 9]


def clf(k):
    if k == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0))


def tangent(X):
    n, ch, T = X.shape; iu = np.triu_indices(ch); out = np.empty((n, len(iu[0])))
    for i in range(n):
        C = X[i] @ X[i].T / T; C += 1e-6 * np.eye(ch)
        w, V = eigh(C); logC = V @ np.diag(np.log(np.maximum(w, 1e-9))) @ V.T
        out[i] = logC[iu]
    return out


def met(y, p):
    return {'ba': float(balanced_accuracy_score(y, p)), 'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'macro_f1': float(f1_score(y, p, average='macro')),
            'recall': [float(recall_score(y, p, labels=[k], average='macro')) for k in range(4)],
            'confusion': confusion_matrix(y, p).tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); args = ap.parse_args(argv)
    X, y, subj = load()
    rows = list(csv.DictReader(open('/home/argonaut/DataDisk/Action/BNCI2014_001/meta.csv', encoding='utf-8')))
    sess = np.array([r['session'] for r in rows])
    assert len(rows) == len(X) and len(subj) == len(X), (len(rows), len(X))
    groups = np.array([f'{s}_{t}' for s, t in zip(subj, sess)])
    m_dev = np.isin(subj, DEV); m_test = np.isin(subj, TEST)
    idx_dev = np.where(m_dev)[0]; idx_test = np.where(m_test)[0]
    print('dev', len(idx_dev), 'test', len(idx_test), flush=True)
    R = r_scores(bandpower_trials(X))
    print('bandpower/R ready', R.shape, flush=True)
    # 逐被试/session EA（无标签），全数据上算与分开算等价（每个 group 只用自己）
    mu = ea(bandpass_epochs(X.astype(np.float64), FS, (8, 13)).astype(np.float32), groups)
    be = ea(bandpass_epochs(X.astype(np.float64), FS, (13, 30)).astype(np.float32), groups)
    wide = ea(bandpass_epochs(X.astype(np.float64), FS, (8, 30)).astype(np.float32), groups)
    del X
    tang = tangent(wide)
    print('features ready', mu.shape, tang.shape, R.shape, flush=True)
    plans = ['csp_lda', 'csp_logreg', 'csp_r4_logreg', 'tangent_lda', 'tangent_logreg']
    kinds = {'csp_lda': 'lda', 'csp_logreg': 'logreg', 'csp_r4_logreg': 'logreg',
             'tangent_lda': 'lda', 'tangent_logreg': 'logreg'}

    def get(pid, tr, te):
        if pid.startswith('csp'):
            A, B = csp_band(mu, tr, te, y); C, D = csp_band(be, tr, te, y)
            a, b = np.concatenate([A, C], 1), np.concatenate([B, D], 1)
            if pid == 'csp_r4_logreg':
                a, b = np.concatenate([a, R[tr]], 1), np.concatenate([b, R[te]], 1)
            return a, b
        return tang[tr], tang[te]

    # ---- 1) dev inner CV 选 top-3 ----
    inner = GroupKFold(n_splits=3)
    scores = {p: [] for p in plans}
    for a, b in inner.split(idx_dev, y[idx_dev], subj[idx_dev]):
        tr, te = idx_dev[a], idx_dev[b]
        for p in plans:
            A, B = get(p, tr, te)
            m = clf(kinds[p]); m.fit(A, y[tr])
            scores[p].append(balanced_accuracy_score(y[te], m.predict(B)))
    means = {p: float(np.mean(v)) for p, v in scores.items()}
    top3 = sorted(means, key=means.get, reverse=True)[:3]
    print('inner means', {p: round(v, 4) for p, v in means.items()}, 'top3', top3, flush=True)

    # ---- 2) 在全部 dev 上重训 top-3，预测 test ----
    probs = []
    for p in top3:
        A, B = get(p, idx_dev, idx_test)
        m = clf(kinds[p]); m.fit(A, y[idx_dev])
        probs.append(m.predict_proba(B))
        print('fit', p, 'done', flush=True)
    P = np.mean(probs, axis=0)
    pred = P.argmax(1)
    y_te = y[idx_test]; subj_te = subj[idx_test]
    res = {'schema': 'bcic2a_test/v1', 'n_dev': int(len(idx_dev)), 'n_test': int(len(idx_test)),
           'dev_inner_means': means, 'top3': top3,
           'primary_test_07_09': met(y_te, pred)}
    m89 = np.isin(subj_te, [8, 9])
    res['secondary_test_08_09'] = met(y_te[m89], pred[m89])
    per_sub = {}
    for s in TEST:
        mm = subj_te == s
        per_sub[str(s)] = float(balanced_accuracy_score(y_te[mm], pred[mm]))
    res['per_subject_ba'] = per_sub
    res['class_order'] = ['feet', 'left_hand', 'right_hand', 'tongue']
    res['note'] = 'pre-registered: dev-only top3 selection, soft-vote, one test run; EA per session (label-free)'
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'bcic2a_test.json').write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    with open(out / 'test_predictions.jsonl', 'w') as fh:
        for i, t in enumerate(idx_test):
            fh.write(json.dumps({'subject': int(subj[t]), 'session': str(sess[t]), 'y_true': int(y[t]),
                                 'prob': [float(x) for x in P[i]], 'pred': int(pred[i])}, ensure_ascii=False) + '\n')
    print('PRIMARY 07-09:', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res['primary_test_07_09'].items() if k != 'confusion'}, flush=True)
    print('SECONDARY 08-09:', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res['secondary_test_08_09'].items() if k != 'confusion'}, flush=True)
    print('per-subject BA', per_sub, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
