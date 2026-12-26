#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_test_oneshot.py — Zyma **预注册一次性 test**（P3，2026-11-14）。

> 本脚本执行 **test 31–35 的第一次也是唯一一次评估**。执行前预注册（见
> `notes/preregistration-5datasets-2026-11-14.md` v1.3 与 `notes/test-budget-2026-11-14.md`）：
>
> 1. 选型：**只用 train（被试 00–25）内部 LOSO 窗级 BA**，在 25 组候选里选（v1.3 网格）；
>    val（26–30）只报不选；
> 2. test：被试 31–35（10 文件 / 290 窗），**只预测一次**；报告窗级 BA（主，对齐 NeuroLM 2,088 窗单位）
>    与文件级 BA/AUC/Kappa，并给被试级 bootstrap CI；
> 3. 训练池（两行都预注册）：
>    - **主口径**：train 00–25（52 文件）训练，val 只作监控；
>    - **附口径**：train+val（62 文件）训练（模型定稿后用满 dev 数据）。
> 4. 特征/模型沿用 R9 的多尺度切空间：{tan5_4s, tan5_2s, bp_rel} × logreg(C=3)（train LOSO 选出）。
> 5. **不允许**：用 test 选阈值/选配置/调任何东西；不允许重复评估。

用法：uv run --extra science python tools/zyma_test_oneshot.py --out runs/<rid>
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
                             confusion_matrix, f1_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.zyma_optimize import (DATA, TRAIN, VAL, feats_from_seg, stack,  # noqa: E402
                                 load_features)
from tools.zyma_neurolm_protocol import read_last60, NW  # noqa: E402
from tools.pred_io import write_predictions  # noqa: E402

DEV_CACHE = Path('runs/exp149-zyma-dev-optimize-20261114/features_multiscale.npz')

TEST = list(range(31, 36))
COLS = ['tan5_4s', 'tan5_2s', 'bp_rel']
C = 3.0


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=C, class_weight='balanced'))


def metrics(y, p, prob=None):
    out = {'n': int(len(y)), 'ba': float(balanced_accuracy_score(y, p)),
           'kappa': float(cohen_kappa_score(y, p)),
           'weighted_f1': float(f1_score(y, p, average='weighted')),
           'recall': [float(recall_score(y, p, labels=[k], average='macro', zero_division=0))
                      for k in (0, 1)],
           'confusion': confusion_matrix(y, p, labels=[0, 1]).tolist()}
    if prob is not None and len(set(np.asarray(y).tolist())) > 1:
        out['auc'] = float(roc_auc_score(y, prob))
    return out


def test_features(cache: Path):
    """只有 test 被试 31–35 的特征（事后单独的缓存文件）。"""
    if cache.exists():
        d = np.load(cache)
        per, start = {}, 0
        for fn in [str(x) for x in d['file_names']]:
            stem = Path(fn).stem
            key = (int(stem.split('_')[0].replace('Subject', '')), int(stem.split('_')[1]))
            per[key] = {k[2:]: d[k][start:start + NW] for k in d.files if k.startswith('X_')}
            start += NW
        return per
    per = {}
    for p in sorted(DATA.glob('Subject*.edf')):
        s = int(p.stem.split('_')[0].replace('Subject', ''))
        if s not in TEST:
            continue
        c = int(p.stem.split('_')[1])
        per[(s, c)] = feats_from_seg(read_last60(p))
    order = sorted(per)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, file_names=np.array([f'Subject{s:02d}_{c}' for s, c in order]),
                        **{f'X_{k}': np.concatenate([per[key][k] for key in order], axis=0)
                           for k in per[order[0]]})
    return per


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = load_features(Path('runs/exp149-zyma-dev-optimize-20261114/features_multiscale.npz'), False)[0]
    test = test_features(out / 'features_test.npz')
    keys_tr, keys_va, keys_te = ([(s, c) for s in TRAIN for c in (1, 2)],
                                 [(s, c) for s in VAL for c in (1, 2)],
                                 [(s, c) for s in TEST for c in (1, 2)])
    res = {'protocol': 'Zyma test 31-35 one-shot (pre-registered v1.3, 2026-11-14)',
           'config': f'tan5_4s+tan5_2s+bp_rel + logreg(C={C})',
           'test_use': '第一次也是唯一一次', 'reports': {}, 'elapsed_s': None}

    Xte, yte_w, yte_f, _ = stack(test, TEST, COLS)
    # 主口径：train 00-25
    Xtr, ytr_w, ytr_f, _ = stack(dev, TRAIN, COLS)
    m = clf().fit(Xtr, ytr_w)
    p_w = m.predict_proba(Xte)[:, 1]
    p_f = np.array([p_w[i * NW:(i + 1) * NW].mean() for i in range(len(keys_te))])
    res['reports']['train00-25'] = {
        'window': metrics(yte_w, (p_w > .5).astype(int), p_w),
        'file': metrics(yte_f, (p_f > .5).astype(int), p_f)}
    # 附口径：train+val
    Xtr2, ytr2_w, _, _ = stack(dev, TRAIN + VAL, COLS)
    m2 = clf().fit(Xtr2, ytr2_w)
    p2_w = m2.predict_proba(Xte)[:, 1]
    p2_f = np.array([p2_w[i * NW:(i + 1) * NW].mean() for i in range(len(keys_te))])
    res['reports']['train00-30'] = {
        'window': metrics(yte_w, (p2_w > .5).astype(int), p2_w),
        'file': metrics(yte_f, (p2_f > .5).astype(int), p2_f)}

    # 被试级 bootstrap（主口径文件级）
    rng = np.random.RandomState(20261114)
    subj_arr = np.array([s for s, _ in keys_te])
    ba_s = []
    for _ in range(2000):
        pick = rng.randint(0, 5, 5)
        idx = np.concatenate([np.where(subj_arr == TEST[p])[0] for p in pick])
        if len(set(yte_f[idx].tolist())) < 2:
            continue
        ba_s.append(balanced_accuracy_score(yte_f[idx], (p_f[idx] > .5).astype(int)))
    res['file_bootstrap_ci95'] = {'n_boot_valid': len(ba_s),
                                  'ci': [float(np.percentile(ba_s, 2.5)),
                                         float(np.percentile(ba_s, 97.5))]}
    res['per_file'] = {f'Subject{s:02d}_{c}': {'prob': float(p_f[i]),
                                               'y': int(yte_f[i])}
                       for i, (s, c) in enumerate(keys_te)}
    # --- 逐 trial 预测落盘（证据层；不改上面任何指标） ---
    tid, sid, rid = [], [], []
    for (s, c) in keys_te:
        for j in range(NW):
            tid.append(f'zyma#sub-{s:02d}/rec{c}/w{j:04d}')
            sid.append(f'sub-{s:02d}')
            rid.append(f'Subject{s:02d}_{c}')
    arms = [{'name': name, 'trial_id': tid, 'subject_id': sid, 'recording_id': rid,
             'y_true': yte_w, 'y_pred': (pw > .5).astype(int),
             'prob': np.stack([1 - pw, pw], 1), 'score_kind': 'probability_pos'}
            for name, pw in (('train00-25', p_w), ('train00-30', p2_w))]
    write_predictions(out, arms, script=Path(__file__),
                      inputs=[DEV_CACHE, out / 'features_test.npz'], classes=[0, 1],
                      table={'result': 'zyma_test.json', 'arms': ['train00-25', 'train00-30']})
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'zyma_test.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
