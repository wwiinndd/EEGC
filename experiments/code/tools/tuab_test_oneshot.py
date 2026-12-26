#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuab_test_oneshot.py — TUAB **预注册一次性 test**（P3，2026-11-14）。

> **官方 eval（276 recordings / 253 患者 / 36,945 窗）的第一次也是唯一一次评估**。
> 预注册（§5 + R15 选型）：
> - 配置：**all128（bp80 + 谱边16 + 谱斜率16 + 总功率16）+ HGB 默认超参（300 iter, lr .1, leaf 63）
>   + class_weight balanced**；阈值 .5（R25 的阈值扫描确认 .5 为 BA 最优）；
> - 训练池：官方 train 2,192 files（299,413 窗），不早停、不调参；
> - test：276 recordings，**只预测一次**；recording 级 BA 主 + AUC/Kappa/wF1/逐类 recall
>   + recording 级 bootstrap CI。

用法：uv run --extra science python tools/tuab_test_oneshot.py --cache <npz> --out runs/<rid>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score, roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.pred_io import write_predictions  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    d = np.load(args.cache)
    X = np.concatenate([d['X_bp80'], d['X_se16'], d['X_slope16'], d['X_tot16']], axis=1)
    y = d['y'].astype(int)
    fidx = d['file_idx'].astype(int)
    fsplit = np.array([str(s) for s in d['file_split']])
    flab = np.array([0 if str(v) == 'normal' else 1 for v in d['file_labels']])
    ws = fsplit[fidx]
    tr, te = ws == 'train', ws == 'test'
    print('train windows', int(tr.sum()), 'test windows', int(te.sum()),
          'test recordings', int(len(np.unique(fidx[te]))), flush=True)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                       class_weight='balanced', random_state=20261114)
    m.fit(X[tr], y[tr])
    p_te = m.predict_proba(X[te])[:, 1]
    p_tr = m.predict_proba(X[tr])[:, 1]   # 仅用于 train 侧参考，不参与任何选择

    def rec_agg(fids, prob):
        ids = np.unique(fids)
        return ids, np.array([prob[fids == i].mean() for i in ids])

    ids_te, sc_te = rec_agg(fidx[te], p_te)
    y_te = np.array([flab[i] for i in ids_te])
    pred = (sc_te > 0.5).astype(int)
    res = {'protocol': 'TUAB 16 bipolar 10 s @200 Hz; pre-registered; one-shot test',
           'test_use': '第一次也是唯一一次',
           'n_test_recordings': int(len(ids_te)), 'n_test_windows': int(te.sum()),
           'test': {'ba': float(balanced_accuracy_score(y_te, pred)),
                    'auc': float(roc_auc_score(y_te, sc_te)),
                    'kappa': float(cohen_kappa_score(y_te, pred)),
                    'weighted_f1': float(f1_score(y_te, pred, average='weighted')),
                    'recall': [float(recall_score(y_te, pred, labels=[k], average='macro',
                                                  zero_division=0)) for k in (0, 1)],
                    'confusion': confusion_matrix(y_te, pred, labels=[0, 1]).tolist()}}
    # window 级参考
    res['window_level'] = {'ba': float(balanced_accuracy_score(y[te], (p_te > .5).astype(int))),
                           'auc': float(roc_auc_score(y[te], p_te)),
                           'kappa': float(cohen_kappa_score(y[te], (p_te > .5).astype(int)))}
    # recording 级 bootstrap
    rng = np.random.RandomState(20261114)
    bas = []
    for _ in range(1000):
        pick = rng.randint(0, len(ids_te), len(ids_te))
        if len(set(y_te[pick].tolist())) < 2:
            continue
        bas.append(balanced_accuracy_score(y_te[pick], pred[pick]))
    res['bootstrap_ci95'] = {'n_valid': len(bas),
                             'ci': [float(np.percentile(bas, 2.5)),
                                    float(np.percentile(bas, 97.5))]}
    # --- 逐 trial 预测落盘（证据层；不改上面任何指标） ---
    names = [str(x) for x in d['file_names']]
    pats = [str(x) for x in d['file_patients']]
    rec_names = [names[int(i)].replace('.edf', '') for i in ids_te]
    rec_pats = [pats[int(i)] for i in ids_te]
    fid_te = fidx[te]
    seen, wi = {}, np.zeros(len(fid_te), dtype=int)
    for pos, f in enumerate(fid_te):
        k = seen.get(int(f), 0)
        wi[pos] = k
        seen[int(f)] = k + 1
    rec_of = {int(i): names[int(i)].replace('.edf', '') for i in ids_te}
    win_tid = [f'tuab#{rec_of[int(f)]}/w{wi[i]:05d}' for i, f in enumerate(fid_te)]
    win_sid = [pats[int(f)] for f in fid_te]
    win_rid = [rec_of[int(f)] for f in fid_te]
    arms = [
        {'name': 'recording', 'trial_id': rec_names, 'subject_id': rec_pats,
         'recording_id': rec_names, 'y_true': y_te, 'y_pred': pred,
         'prob': np.stack([1 - sc_te, sc_te], 1), 'score_kind': 'probability_pos'},
        {'name': 'window', 'trial_id': win_tid, 'subject_id': win_sid,
         'recording_id': win_rid, 'y_true': y[te], 'y_pred': (p_te > .5).astype(int),
         'prob': np.stack([1 - p_te, p_te], 1), 'score_kind': 'probability_pos'},
    ]
    write_predictions(out, arms, script=Path(__file__), inputs=[Path(args.cache)],
                      classes=[0, 1],
                      table={'result': 'tuab_test.json',
                             'arms': ['recording (primary, 276)', 'window (36,945, derived)']})
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'tuab_test.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
