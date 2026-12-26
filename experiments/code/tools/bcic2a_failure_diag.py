#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_failure_diag.py — 诊断 BCIC test 为什么低于 chance（一次性 test 之后的审计，不参与选择）。"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.bcic2a_csbrain_protocol import CLASSES, TRAIN, TEST, block_cov, load, preprocess
from tools.bcic2a_test_oneshot import band, csp_filters, csp_feat, clf
import csv

def main():
    base = Path('/home/argonaut/DataDisk/Action/BNCI2014_001')
    X = np.load(base/'X.npy').astype(np.float64)
    y = np.load(base/'labels.npy')
    rows = list(csv.DictReader(open(base/'meta.csv')))
    subj = np.array([r['subject'] for r in rows]); sess = np.array([r['session'] for r in rows])
    run = np.array([r['run'] for r in rows])
    keep = np.array([(s, ss, rr) not in {('4','1test','0'), ('4','1test','1')}
                     for s, ss, rr in zip(subj, sess, run)])
    yv = np.array([CLASSES.index(v) for v in y])
    X, yv, subj, sess = X[keep], yv[keep], subj[keep], sess[keep]
    tr = np.isin(subj, TRAIN); te = np.isin(subj, TEST)
    Xp = preprocess(X); sig = band(Xp, 8, 30)

    out = {}
    filt = csp_filters(sig[tr], yv[tr], comps=4)
    Ftr = csp_feat(sig[tr], filt); m = clf().fit(Ftr, yv[tr])
    # 1) 逐 test 被试
    for s in TEST:
        idx = subj == s
        pred = m.predict(csp_feat(sig[idx], filt))
        from sklearn.metrics import balanced_accuracy_score, confusion_matrix
        out[f'test_subj_{s}'] = {'n': int(idx.sum()),
                                 'ba': float(balanced_accuracy_score(yv[idx], pred)),
                                 'pred_hist': np.bincount(pred, minlength=4).tolist(),
                                 'confusion': confusion_matrix(yv[idx], pred, labels=list(range(4))).tolist()}
    # 2) 同被试跨 session（同特征、训练只用该被试 0train）
    for s in TEST:
        i0 = (subj == s) & (sess == '0train'); i1 = (subj == s) & (sess == '1test')
        f = csp_filters(sig[i0], yv[i0], comps=4)
        mm = clf().fit(csp_feat(sig[i0], f), yv[i0])
        pred = mm.predict(csp_feat(sig[i1], f))
        from sklearn.metrics import balanced_accuracy_score
        out[f'within_subj_{s}'] = float(balanced_accuracy_score(yv[i1], pred))
    # 3) 幅度/频谱漂移：每个 session 的平均 log 带功率（22 导 × 5 band）
    from scipy.signal import welch
    feats = {}
    for s in sorted(set(subj.tolist())):
        for ss in ('0train', '1test'):
            idx = (subj == s) & (sess == ss)
            if idx.sum() == 0: continue
            f, pxx = welch(Xp[idx], fs=200.0, nperseg=200, noverlap=100, axis=-1)
            bp = []
            for lo, hi in [(1,4),(4,8),(8,13),(13,30),(30,40)]:
                mk = (f>=lo)&(f<hi); bp.append(pxx[:,:,mk].sum(axis=-1).mean(axis=0))
            feats[f'{s}|{ss}'] = np.log10(np.maximum(np.concatenate(bp), 1e-20))
    keys = list(feats); mat = np.stack([feats[k] for k in keys])
    mu, sd = mat.mean(0), mat.std(0)+1e-9
    Z = (mat-mu)/sd
    d = {}
    for i,k1 in enumerate(keys):
        for j,k2 in enumerate(keys):
            if i<j: d[f'{k1}__vs__{k2}'] = float(np.linalg.norm(Z[i]-Z[j])/np.sqrt(Z.shape[1]))
    import itertools
    def grp(k):
        s = k.split('|')[0]
        return 'test' if s in TEST else 'train'
    tt, trt, tet = [], [], []
    for k1, k2 in itertools.combinations(keys, 2):
        g1, g2 = grp(k1), grp(k2)
        v = d[f'{k1}__vs__{k2}'] if f'{k1}__vs__{k2}' in d else d[f'{k2}__vs__{k1}']
        if g1 == g2 == 'train': tt.append(v)
        elif g1 == g2 == 'test': tet.append(v)
        else: trt.append(v)
    out['spectral_shift'] = {'mean_dist_train_train': float(np.mean(tt)),
                             'mean_dist_train_test': float(np.mean(trt)),
                             'mean_dist_test_test': float(np.mean(tet)),
                             'note': '各 session 平均 log 带功率（22 导×5 带）；按 train 标准化后 RMS z 距离'}
    Path('runs/exp178-bcic2a-failure-diag-20261114/diag.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != 'spectral_shift'}, indent=1, ensure_ascii=False))
    print('spectral shift:', {k: round(v,3) if isinstance(v,float) else v for k,v in out['spectral_shift'].items() if k!='pairwise_rms_z_distance'})

if __name__ == '__main__': main()
