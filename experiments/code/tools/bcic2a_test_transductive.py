#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_test_transductive.py — BCIC-IV-2a **新协议一次性 test**（转导，预注册 v1）。

预注册：[`notes/preregistration-bcic2a-transductive-2026-11-14.md`]，机读
`runs/<rid>/prereg.json`（脚本读入并断言一致、记录 sha256）。
**一次运行出全部数字，不做任何 test 侧调整。**

协议（与预注册逐项对应）：
  1. BNCI2014-001，22 导，删 A04T run0–1 的 96 trial；train A01–05 / test A08–09（val 不用）；
  2. 逐 trial 去均值 → 0.3–40 Hz（5 阶零相位）→ 前 1,000 → 800 @200 Hz；
  3. EA（transductive）：按 subject_session 用 train+test **无标签**数据白化；
  4. 8–30 Hz 切空间 253 维；
  5. CORAL(λ=.1)：target(A08–09) 特征协方差对齐到 source(A01–05)；
  6. LDA(shrinkage='auto') + 自训练 2 轮（conf ≥ .8）；
  7. secondary：EA+切空间+LDA（无 CORAL、无自训练）；
  8. 指标：BA 主 + Kappa/wF1/逐类 recall/混淆/逐被试 BA + trial bootstrap CI（2,000, seed 20261114）。

用法：
  .venv/bin/python tools/bcic2a_test_transductive.py --prereg <prereg.json> --out <json>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, recall_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.bcic2a_csbrain_protocol import preprocess, DROP  # noqa: E402
from tools.bcic2a_align_dev import (clf, coral_features, covs, ea_whiten, tangent)  # noqa: E402
from tools.pred_io import write_predictions  # noqa: E402

BASE = Path('/home/argonaut/DataDisk/Action/BNCI2014_001')
CLASSES = ['feet', 'left_hand', 'right_hand', 'tongue']
TRAIN = ['1', '2', '3', '4', '5']
TEST = ['8', '9']


def load_all():
    X = np.load(BASE / 'X.npy').astype(np.float64)
    yraw = np.load(BASE / 'labels.npy')
    rows = list(csv.DictReader(open(BASE / 'meta.csv', encoding='utf-8')))
    subj = np.array([r['subject'] for r in rows])
    sess = np.array([r['session'] for r in rows])
    run = np.array([r['run'] for r in rows])
    keep = np.array([(s, ss, rr) not in DROP for s, ss, rr in zip(subj, sess, run)])
    assert len(rows) == len(X) == 5184
    y = np.array([CLASSES.index(v) for v in yraw])
    return X[keep], y[keep], subj[keep], sess[keep]


def metrics(y, p):
    return {'n': int(len(y)),
            'ba': float(balanced_accuracy_score(y, p)),
            'kappa': float(cohen_kappa_score(y, p)),
            'weighted_f1': float(f1_score(y, p, average='weighted')),
            'recall_per_class': {c: float(recall_score(y, p, labels=[k], average='macro',
                                                       zero_division=0))
                                 for k, c in enumerate(CLASSES)},
            'confusion': confusion_matrix(y, p, labels=list(range(4))).tolist()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--prereg', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    prereg_path = Path(args.prereg)
    prereg = json.loads(prereg_path.read_text(encoding='utf-8'))
    sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    assert prereg['self_training'] == {'rounds': 2, 'conf': 0.8, 'class_balance': False}
    assert prereg['coral']['lam'] == 0.1
    assert 'target_to_source' in prereg['coral']['formula']
    assert prereg['split']['train'] == TRAIN and prereg['split']['test'] == TEST

    X, y, subj, sess = load_all()
    assert set(np.unique(subj)) == set(TRAIN + ['6', '7'] + TEST), np.unique(subj)
    Xp = preprocess(X)
    groups = np.array([f'{s}|{ss}' for s, ss in zip(subj, sess)])
    tr = np.isin(subj, TRAIN)
    te = np.isin(subj, TEST)
    print(f'train {tr.sum()} test {te.sum()}; test labels used only for evaluation', flush=True)

    # 3. EA（transductive：用 train+test 全部无标签数据）
    Xw = ea_whiten(Xp, groups)
    # 4. 8–30 Hz 切空间
    from tools.bcic2a_kernel_dev import band
    Z = tangent(covs(band(Xw, 8.0, 30.0)))
    Zs, Zt = Z[tr], Z[te]

    # 7. secondary：EA + tangent + LDA
    m0 = clf('lda').fit(Zs, y[tr])
    p0 = m0.predict(Zt)
    res = {'schema': 'bcic2a_test_transductive/v1',
           'prereg': str(prereg_path), 'prereg_sha256': sha,
           'train_n': int(tr.sum()), 'test_n': int(te.sum()),
           'transductive': True,
           'test_usage': prereg['test_usage'],
           'secondary_ea_tan_lda': metrics(y[te], p0),
           'coral_formula': 'A = Ct^{-1/2} Cs^{1/2} applied to target (pre-registered direction)'}

    # 5-6. primary：CORAL + LDA + 自训练 2 轮
    # 预注册口径：target 特征协方差对齐到 source（Ct^{-1/2} Cs^{1/2}）
    Zt_aligned = coral_features(Zs, Zt, lam=prereg['coral']['lam'],
                                direction='target_to_source')
    Xtr, ytr = [Zs], [y[tr]]
    for _ in range(prereg['self_training']['rounds']):
        m = clf('lda').fit(np.vstack(Xtr), np.concatenate(ytr))
        p = m.predict_proba(Zt_aligned)
        conf = p.max(1) >= prereg['self_training']['conf']
        print(f'self-train: confident {int(conf.sum())}/{len(conf)}', flush=True)
        if conf.sum() == 0:
            break
        Xtr.append(Zt_aligned[conf]); ytr.append(p.argmax(1)[conf])
    m = clf('lda').fit(np.vstack(Xtr), np.concatenate(ytr))
    pred = m.predict(Zt_aligned)
    res['primary_coral_self_train'] = metrics(y[te], pred)
    te_subj = subj[te]
    res['primary_coral_self_train']['per_subject_ba'] = {
        s: float(balanced_accuracy_score(y[te][te_subj == s], pred[te_subj == s]))
        for s in TEST}
    res['secondary_ea_tan_lda']['per_subject_ba'] = {
        s: float(balanced_accuracy_score(y[te][te_subj == s], p0[te_subj == s]))
        for s in TEST}

    # 8. trial bootstrap CI（primary）
    rng = np.random.default_rng(prereg['metrics']['bootstrap']['seed'])
    yt, pt = y[te], pred
    bs = []
    for _ in range(prereg['metrics']['bootstrap']['n']):
        idx = rng.integers(0, len(yt), len(yt))
        bs.append(balanced_accuracy_score(yt[idx], pt[idx]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    res['primary_coral_self_train']['ci95'] = [float(lo), float(hi)]
    # --- 逐 trial 预测落盘（证据层；不改上面任何指标） ---
    seen, ti = {}, np.zeros(int(te.sum()), dtype=int)
    for pos, key in enumerate(zip(subj[te], sess[te])):
        k = seen.get(key, 0)
        ti[pos] = k
        seen[key] = k + 1
    tid = [f'bcic#{sc}/s{sess_}/t{ti[i]:03d}'
           for i, (sc, sess_) in enumerate(zip(subj[te], sess[te]))]
    sid = [f'A{sc}' for sc in subj[te]]
    rid = [f'A{sc}/s{sess_}' for sc, sess_ in zip(subj[te], sess[te])]
    arms = [
        {'name': 'primary_coral_self_train', 'trial_id': tid, 'subject_id': sid,
         'recording_id': rid, 'y_true': y[te], 'y_pred': pred,
         'prob': m.predict_proba(Zt_aligned), 'score_kind': 'probability_predicted_class'},
        {'name': 'secondary_ea_tan_lda', 'trial_id': tid, 'subject_id': sid,
         'recording_id': rid, 'y_true': y[te], 'y_pred': p0,
         'prob': m0.predict_proba(Zt), 'score_kind': 'probability_predicted_class'},
    ]
    write_predictions(Path(args.out).parent, arms, script=Path(__file__),
                      inputs=[BASE / 'X.npy', BASE / 'labels.npy', BASE / 'meta.csv',
                              prereg_path],
                      classes=list(range(4)),
                      table={'result': Path(args.out).name,
                             'arms': ['primary_coral_self_train', 'secondary_ea_tan_lda'],
                             'transductive': 'EA 用 train+test 无标签数据；CORAL/自训练只作用于 target 无标签特征'})
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'primary': {k: res['primary_coral_self_train'][k]
                                  for k in ('ba', 'kappa', 'weighted_f1', 'ci95')},
                      'secondary': {k: res['secondary_ea_tan_lda'][k]
                                    for k in ('ba', 'kappa', 'weighted_f1')},
                      'per_subject_primary': res['primary_coral_self_train']['per_subject_ba']},
                     indent=1), flush=True)
    print('wrote', out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
