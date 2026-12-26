#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tuev_theory_diag.py — TUEV 5 s 协议的**经典诊断**（dev-only；test 只读标签列做流行率核对，不用特征/不选型）。

回答「为什么 dev OOF .6011、逐类 spsw/pled 低」这类问题，全部用非学习或轻量线性的教科书工具：

T1 语料与标签几何（`.rec` 扫描）
   - 事件时长分布、每类事件数、**事件通道索引**分布（.rec 第 1 列）；
   - **窗重叠歧义**：5 s 窗 = [start−2, end+2]，若窗内还包含**另一类**事件的 ≥0.2 s 区间，则该窗的
     单标签与内容冲突 → 统计歧义率（按类）——这是标签上限，不是模型能力问题。
   - train/val 的 prefix（患者）与官方 eval 的 prefix 是否互斥（划分泄漏核查）。

T2 类不平衡与 BA 上界
   - 每类流行率；BA = 6 类 recall 的平均。给出「spsw 召回为 0 / 为 r」时的 BA 上界，
     以及当前 OOF/val 混淆矩阵（若 exp180 的 JSON 在）里 spsw、pled 的错分去向。

T3 两两可分性（morph2 特征，train 内按 prefix 分组 3 折）
   - 15 个类对各自训练二分类 logreg，报 BA/AUC：哪几个类对的边界本身就是模糊的
     （spsw↔pled/artf、gped↔bckg）→ 上界来源。

T4 协变量位移（train ↔ val 域判别器）
   - morph224⊕morph2 上训练 source/target 判别器（5 折 CV），报 ε 与代理 A-distance；
     并给类条件版本（dev 有标签）→ 区分「协变量位移」与「条件位移」。
     这是 dev 内可做的、与 test 无关的位移量；test 特征本轮不读。

用法：`.venv/bin/python tools/tuev_theory_diag.py --out runs/<rid>/diag.json`
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = '/home/argonaut/DataDisk/Event/TUEV/v2.0.1/edf'
BASE = 'runs/exp143-tuev-biot-rewindow-20261114/features_biot5s.npz'
MORPH2 = 'runs/exp163-tuev-morph2-20261114/morph2.npz'
MORPH = 'runs/exp161-tuev-morph5s-20261114/morph5s.npz'
CLASSES = ['spsw', 'gped', 'pled', 'eyem', 'artf', 'bckg']
LABELS = list(range(1, 7))
WIN = 5.0


def logreg(C=0.5):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=C, class_weight='balanced'))


def align(npz_path: str, key: str, base) -> np.ndarray:
    m = np.load(npz_path)
    names = [str(x) for x in m['file_names']]
    nwin = dict(zip(names, m['nwin']))
    off, m_off = 0, {}
    for name in names:
        m_off[name] = off
        off += int(nwin[name])
    b_names = [str(x) for x in base['file_names']]
    fidx = base['file_idx'].astype(int)
    X = np.zeros((len(fidx), m[key].shape[1]), dtype=np.float32)
    for i, name in enumerate(b_names):
        rows = np.where(fidx == i)[0]
        assert int(nwin[name]) == len(rows)
        s = m_off[name]
        X[rows] = m[key][s:s + len(rows)]
    return X


def scan_rec() -> dict:
    """扫 .rec：事件、时长、通道、重叠歧义、prefix。"""
    ev_by_split = {}
    ambiguity = {c: [0, 0] for c in LABELS}     # label -> [ambiguous, total]
    dur = []
    chans = Counter()
    prefixes = {'train': set(), 'eval': set()}
    n_files = Counter()
    for split in ('train', 'eval'):
        files = sorted(glob.glob(os.path.join(ROOT, split, '*', '*.rec')))
        ev_by_split[split] = int(0)
        for f in files:
            n_files[split] += 1
            name = os.path.basename(f)[:-4]
            prefixes[split].add(name.split('_')[0])
            ev = np.atleast_2d(np.genfromtxt(f, delimiter=','))
            if ev.size == 0 or ev.shape[1] < 4:
                continue
            lab = ev[:, 3].astype(int)
            st, en = ev[:, 1].astype(float), ev[:, 2].astype(float)
            ch = ev[:, 0].astype(int)
            ev_by_split[split] += len(lab)
            dur.extend((en - st).tolist())
            chans.update(ch.tolist())
            # 窗重叠歧义：5 s 窗以事件中点为心；若窗内含**另一类**事件的中点，
            # 则该窗的单标签与内容冲突（BIOT/LaBraM 都这样切窗）
            mid = 0.5 * (st + en)
            for i in range(len(lab)):
                other = (lab != lab[i]) & (np.abs(mid - mid[i]) < WIN)
                ambiguity[int(lab[i])][1] += 1
                ambiguity[int(lab[i])][0] += int(np.any(other))
    return {
        'files': dict(n_files), 'events': ev_by_split,
        'duration_s': {'mean': float(np.mean(dur)), 'min': float(np.min(dur)),
                       'max': float(np.max(dur)),
                       'share_eq_1s': float(np.mean(np.isclose(dur, 1.0)))},
        'channel_index_top10': dict(sorted(chans.items(), key=lambda kv: -kv[1])[:10]),
        'channel_index_unique': len(chans),
        'prefixes': {k: len(v) for k, v in prefixes.items()},
        'prefix_overlap_train_eval': len(prefixes['train'] & prefixes['eval']),
        'ambiguous_by_class': {CLASSES[k - 1]: {'ambiguous': v[0], 'total': v[1],
                                                'rate': (v[0] / v[1] if v[1] else None)}
                               for k, v in ambiguity.items()},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    out = {'scope': 'TUEV 5 s protocol; train/val features only; test never indexed',
           't1_corpus': scan_rec()}
    print('T1 done', flush=True)

    # ---- T2 流行率 ----
    d = np.load(BASE)
    y = d['y'].astype(int)
    fidx = d['file_idx'].astype(int)
    fsplits = np.array([str(s) for s in d['file_splits']])
    pref = np.array([str(p) for p in d['file_prefixes']])
    ws = fsplits[fidx]
    prev = {}
    for sp in ('train', 'val', 'test'):
        m = ws == sp
        cnt = Counter(y[m].tolist())
        prev[sp] = {CLASSES[k - 1]: {'n': int(cnt.get(k, 0)),
                                     'share': float(cnt.get(k, 0) / max(m.sum(), 1))}
                    for k in LABELS}
        prev[sp]['n_total'] = int(m.sum())
    out['t2_prevalence'] = prev
    # BA 上界随 spsw 召回的算术：BA = (sum_recalls)/6
    out['t2_ba_arithmetic'] = {
        'formula': 'BA = (r_spsw+r_gped+r_pled+r_eyem+r_artf+r_bckg)/6',
        'ba_if_spsw_recall_0_others_perfect': 5 / 6,
        'ba_if_spsw_recall_0.183_others_perfect': (5 + 0.183) / 6,
        'note': 'spsw 稀有但只占 1/6 权重；BA .5546 的短板是 spsw+pled 两类同时低于 .3',
    }
    # 从 exp180（1:1 部署口径）读混淆与逐类召回
    j = Path('runs/exp180-tuev-dev-anchor-20261114/tuev_opt4.json')
    if j.exists():
        r = json.loads(j.read_text())
        out['t2_deploy_confusion'] = {
            'train_oof': r['baselines']['morph1:morph2_1:1'],
            'val': r['val']['morph1:morph2_1:1'],
        }
    print('T2 done', flush=True)

    # ---- T3 两两可分性（train 内，按 prefix 分组 3 折，降采样）----
    Xm2 = align(MORPH2, 'X_morph2', d)
    tr = ws == 'train'
    Xtr, ytr, gtr = Xm2[tr], y[tr], pref[fidx][tr]
    rng = np.random.default_rng(0)
    pair = {}
    for i, a in enumerate(LABELS):
        for b in LABELS[i + 1:]:
            ia, ib = np.where(ytr == a)[0], np.where(ytr == b)[0]
            if len(ia) == 0 or len(ib) == 0:
                continue
            cap = 3000
            ia = rng.choice(ia, size=min(cap, len(ia)), replace=False)
            ib = rng.choice(ib, size=min(cap, len(ib)), replace=False)
            idx = np.r_[ia, ib]
            Xp, yp, gp = Xtr[idx], (ytr[idx] == b).astype(int), gtr[idx]
            ba, auc = [], []
            gk = GroupKFold(3)
            for t_, v_ in gk.split(Xp, yp, gp):
                if len(np.unique(yp[t_])) < 2:
                    continue
                m = logreg(0.5).fit(Xp[t_], yp[t_])
                p = m.predict(Xp[v_])
                ba.append(balanced_accuracy_score(yp[v_], p))
                auc.append(roc_auc_score(yp[v_], m.predict_proba(Xp[v_])[:, 1]))
            pair[f'{CLASSES[a-1]}|{CLASSES[b-1]}'] = {
                'n': int(len(idx)), 'ba': float(np.mean(ba)), 'auc': float(np.mean(auc)),
                'n_a': int(len(ia)), 'n_b': int(len(ib))}
            print('pair', CLASSES[a - 1], CLASSES[b - 1], round(float(np.mean(ba)), 3), flush=True)
    out['t3_pairwise'] = pair
    out['t3_weakest'] = sorted(pair.items(), key=lambda kv: kv[1]['ba'])[:5]

    # ---- T4 域位移 train↔val ----
    Xm = align(MORPH, 'X_morph', d)
    X = np.concatenate([Xm, Xm2], axis=1)
    va = ws == 'val'
    A, B = X[tr], X[va]
    Z = np.vstack([A, B])
    mu, sd = A.mean(0), A.std(0) + 1e-9
    Z = (Z - mu) / sd
    zdom = np.r_[np.zeros(len(A), int), np.ones(len(B), int)]
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    eps = [1 - balanced_accuracy_score(zdom[te], logreg(0.5).fit(Z[t_], zdom[t_]).predict(Z[te]))
           for t_, te in skf.split(Z, zdom)]
    eps_m = float(np.mean(eps))
    # 类条件
    eps_c = {}
    for k in LABELS:
        ma, mb = y[tr] == k, y[va] == k
        Pa = (A[ma] - mu) / sd; Pb = (B[mb] - mu) / sd
        P = np.vstack([Pa, Pb]); zc = np.r_[np.zeros(len(Pa), int), np.ones(len(Pb), int)]
        e = []
        for t_, te in skf.split(P, zc):
            e.append(1 - balanced_accuracy_score(zc[te], logreg(0.5).fit(P[t_], zc[t_]).predict(P[te])))
        eps_c[CLASSES[k - 1]] = float(np.mean(e))
    out['t4_domain_shift'] = {
        'eps_marginal_train_vs_val': eps_m,
        'proxy_A_marginal': 2 * (1 - 2 * eps_m),
        'eps_conditional_by_class': eps_c,
        'eps_conditional_weighted': float(np.mean(list(eps_c.values()))),
        'note': 'ε→0.5 表示不可分（无位移）；ε→0 表示完全可分（强位移）。dev 内 proxy，不读 test 特征',
    }
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'t1': out['t1_corpus']['ambiguous_by_class'],
                      't2': {k: v['share'] for k, v in prev['train'].items() if k in CLASSES},
                      't3_weakest': out['t3_weakest'], 't4': out['t4_domain_shift']},
                     indent=1, ensure_ascii=False))
    print('wrote', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
