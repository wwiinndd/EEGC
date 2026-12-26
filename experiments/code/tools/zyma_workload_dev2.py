#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_workload_dev2.py — Zyma **零样本**（无被试适配）再挖掘，只评 LOSO-31。

背景：exp134 得到零样本最好 `tan5`（5 频带切空间）LOSO-31 BA .7419 / AUC .8085；
被试内 z（transductive）能到 .9194 但不能对 Uni 比。本轮只找**零样本**还能不能更高。

## 预注册（写之前写死）

- 评价：**LOSO-31（sub-00…30，62 文件）**；阈值固定 .5；文件级 = 窗概率均值；
  **不读 test 31–35**；
- 数据：`runs/exp133-zyma-workload-20261113/features.npz`（bp95 / bp247 / tan5 / bp247_tan5 已缓存）；
- 变体（全部无标签、逐窗构造）：
  1. `tan5`（基线 .7419）
  2. `tan_a` / `tan_ab` / `tan_tab`：只留 alpha / alpha+beta / theta+alpha+beta 的切空间块；
  3. `bp_spatial`：bp95 每窗减去跨导均值（空间中心化，去掉全导共同增益）；
  4. `tan5+bp_spatial`；
  5. `tan5+rel_ratio`：切空间 + 19 导 θ/α 与 α/β 比（38 维）；
  6. `bp247_spatial`：bp247 的 log 功率部分做空间中心化 + 原有相对功率/比值；
- 模型：LDA(lsqr, shrinkage)（主）；对前三名再加 logreg(C=1, balanced)；
- 判定：BA ≥ **.7519**（基线 +1 pp）才算提升；否则记负结果。

用法：`uv run --extra science python tools/zyma_workload_dev2.py --cache runs/exp133-zyma-workload-20261113/features.npz --out runs/exp139-zyma-dev2-20261113/dev2.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']
POOL = list(range(0, 31))
BASE_BA = 0.7419


def clf(kind):
    if kind == 'lda':
        return make_pipeline(StandardScaler(), LDA(solver='lsqr', shrinkage='auto'))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    t0 = time.time()

    d = np.load(args.cache)
    fsubj = d['file_subject'].astype(int)
    flab = d['file_label'].astype(int)
    nwin = d['file_nwin'].astype(int)
    off = np.concatenate([[0], np.cumsum(nwin)])
    owner = np.repeat(np.arange(len(fsubj)), nwin)
    y_win = flab[owner]
    X = {k[2:]: d[k].astype(np.float64) for k in d.files if k.startswith('X_')}
    print('cache', {k: v.shape for k, v in X.items()}, flush=True)

    bp95 = X['bp95']                     # (n,95) = 19ch × 5band, 按 ch-major
    bp247 = X['bp247']
    tan5 = X['tan5']                     # (n,950) = 5 band × 190

    # 逐窗空间中心化（每窗减去 19 导均值，按 band 分组）
    def spatial_center(bp):
        n, d_ = bp.shape
        b = d_ // 19
        out = bp.reshape(n, b, 19).copy()
        out -= out.mean(axis=2, keepdims=True)
        return out.reshape(n, d_)

    bp95_s = spatial_center(bp95)
    # bp247 的前 95 维是 log 功率，中间 95 是相对功率，后 57 是比值
    bp247_s = np.concatenate([spatial_center(bp247[:, :95]), bp247[:, 95:]], axis=1)

    # 切空间分块：tan5 = 5 × 190
    blocks = {b: tan5[:, i * 190:(i + 1) * 190] for i, b in enumerate(BANDS)}
    tan_a = blocks['alpha']
    tan_ab = np.concatenate([blocks['alpha'], blocks['beta']], 1)
    tan_tab = np.concatenate([blocks['theta'], blocks['alpha'], blocks['beta']], 1)

    # 频带比（19 导 × 2）：用 bp95 重算 —— theta/alpha、alpha/beta
    b_map = {b: bp95[:, i * 19:(i + 1) * 19] for i, b in enumerate(BANDS)}
    ratios = np.concatenate([b_map['theta'] - b_map['alpha'],       # log 域相减 = 比值
                             b_map['alpha'] - b_map['beta']], 1)

    variants = {
        'tan5': tan5,
        'tan_a': tan_a,
        'tan_ab': tan_ab,
        'tan_tab': tan_tab,
        'bp_spatial': bp95_s,
        'tan5+bp_spatial': np.concatenate([tan5, bp95_s], 1),
        'tan5+rel_ratio': np.concatenate([tan5, ratios], 1),
        'bp247_spatial': bp247_s,
    }

    def loso(F, kind):
        probs = np.full(len(fsubj), np.nan)
        for s in POOL:
            m_te = fsubj == s
            m_tr = np.isin(fsubj, [x for x in POOL if x != s])
            tr = np.concatenate([np.arange(off[i], off[i + 1]) for i in np.where(m_tr)[0]])
            te = np.concatenate([np.arange(off[i], off[i + 1]) for i in np.where(m_te)[0]])
            mdl = clf(kind); mdl.fit(F[tr], y_win[tr])
            p = mdl.predict_proba(F[te])[:, 1]
            pos = 0
            for i in np.where(m_te)[0]:
                probs[i] = p[pos:pos + nwin[i]].mean(); pos += nwin[i]
        m = np.isin(fsubj, POOL)
        yt, pt = flab[m], probs[m]
        sub_ba = [float(balanced_accuracy_score(flab[fsubj == s],
                                                (probs[fsubj == s] >= .5).astype(int))) for s in POOL]
        return {'ba': float(balanced_accuracy_score(yt, (pt >= .5).astype(int))),
                'auc': float(roc_auc_score(yt, pt)),
                'subject_ba_mean': float(np.mean(sub_ba)),
                'n_perfect': int(sum(1 for b in sub_ba if b == 1.0))}

    res = {}
    for name, F in variants.items():
        r = loso(F, 'lda')
        r['features'] = name; r['model'] = 'lda'; r['dim'] = int(F.shape[1])
        res[f'{name}|lda'] = r
        print(f"  LDA {name:18s} d={F.shape[1]:5d} BA={r['ba']:.4f} AUC={r['auc']:.4f} "
              f"perfect={r['n_perfect']}/31", flush=True)
    top = sorted([r for r in res.values() if r['model'] == 'lda'],
                 key=lambda r: -r['ba'])[:3]
    for r0 in top:
        r = loso(variants[r0['features']], 'logreg')
        r['features'] = r0['features']; r['model'] = 'logreg'; r['dim'] = r0['dim']
        res[f"{r0['features']}|logreg"] = r
        print(f"  LOGREG {r0['features']:18s} BA={r['ba']:.4f} AUC={r['auc']:.4f}", flush=True)

    best = max(res.values(), key=lambda r: r['ba'])
    out = {'schema': 'zyma_workload_dev2/v1', 'pool': POOL, 'test_read': False,
           'protocol': {'variants': list(variants), 'threshold': 0.5,
                        'criterion': f'BA >= {BASE_BA + 0.01:.4f} to claim improvement'},
           'baseline_ba': BASE_BA, 'results': res, 'best': best,
           'improved': bool(best['ba'] >= BASE_BA + 0.01), 'runtime_s': round(time.time() - t0, 1)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print('BEST', best, 'improved', out['improved'], 'in', out['runtime_s'], 's', flush=True)


if __name__ == '__main__':
    main()
