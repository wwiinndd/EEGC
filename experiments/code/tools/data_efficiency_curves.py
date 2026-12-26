#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""data_efficiency_curves.py — 五个数据集的**训练数据量–性能曲线**（dev-only，非 DL）。

回答用户 2026-11-15：「用更少的数据，是少做片段预测，还是每个预测只用一部分片段？」
本脚本只变**训练数据量**（训练被试/患者/文件），验证集固定；**不碰 test、不做选择**。

五个数据集（各自代表性配置，固定不调参）：
  - BCIC：CSBrain 划分；train A01–05，val A06–07；配置：零样本 CSP+SVM / EA+切空间+LDA（transductive）；
    训练量轴：训练被试子集（k=1..5 全枚举）与每被试 trial 比例 {25,50,100}%。
  - Zyma：NeuroLM 划分；train 00–25，val 26–30；配置：base logreg(C=3) / 逐被试中心化（transductive）；
    训练量轴：训练被试数 {5,10,15,20,26}，每个 5 个随机子集。
  - TUEV：5 s 协议；train 286 文件，val 73 文件；配置：morph224⊕morph2 等权；
    训练量轴：训练文件比例 {25,50,75,100}%（嵌套随机子集，2 次）。
  - TUAB：16 双极 10 s；train 2,192 文件 / 1,660 患者，val 522 文件 / 415 患者；
    配置：all128 + HGB（零样本）/ 患者内中心化 + HGB（transductive）；轴：训练患者比例。
  - HMC：CSBrain 100/25/26；train 100 患者，val 25 患者；配置：base84 + HGB（零样本）/
    被试内中心化 + HGB（transductive）；轴：训练患者比例。

输出：`curves.json` + 标准化多面板 `curves.png`（样式见 [`plot_style.py`](plot_style.py)：
统一字体、图例位置、配色、面板布局）。

用法：
  .venv/bin/python tools/data_efficiency_curves.py --dataset all --out runs/<rid> --plot runs/<rid>/curves.png
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ----------------------------------------------------------------------------- BCIC
def curve_bcic():
    from tools.bcic2a_csbrain_protocol import load, preprocess, TRAIN, VAL
    from tools.bcic2a_regcsp_dev import csp_filters, csp_feat, band, clf as bcic_clf
    from tools.bcic2a_align_dev import covs, tangent, ea_whiten

    X, y, subj, sess, _ = load()
    Xp = preprocess(X)
    groups = np.array([f'{s}|{ss}' for s, ss in zip(subj, sess)])
    trm = np.isin(subj, TRAIN)
    vam = np.isin(subj, VAL)
    va = np.where(vam)[0]
    print(f'bcic: train {trm.sum()} val {vam.sum()}', flush=True)
    wide = band(Xp, 8.0, 30.0)
    Z = tangent(covs(band(ea_whiten(Xp, groups), 8.0, 30.0)))
    yva = y[va]
    tr_idx_all = np.where(trm)[0]

    def fit_csp_svm(tr_idx):
        filt = csp_filters(wide[tr_idx], y[tr_idx], comps=2, mode='std')
        m = bcic_clf('svm').fit(csp_feat(wide[tr_idx], filt), y[tr_idx])
        return m.predict_proba(csp_feat(wide[va], filt))

    def fit_tan_ea(tr_idx):
        return bcic_clf('lda').fit(Z[tr_idx], y[tr_idx]).predict_proba(Z[va])

    res = {'dataset': 'BCIC-IV-2a', 'val': 'A06–A07 fixed (1,152 trials)',
           'x_unit': 'training subjects (A01–A05)', 'subject_curve': [], 'trial_fraction_curve': []}
    for k in range(1, len(TRAIN) + 1):
        bas = []
        for combo in combinations(TRAIN, k):
            tr_idx = tr_idx_all[np.isin(subj[tr_idx_all], list(combo))]
            bas.append((balanced_accuracy_score(yva, fit_csp_svm(tr_idx).argmax(1)),
                        balanced_accuracy_score(yva, fit_tan_ea(tr_idx).argmax(1))))
        bas = np.array(bas)
        res['subject_curve'].append({
            'frac': k / len(TRAIN), 'k_subjects': k, 'n_subsets': int(len(bas)),
            'zero_shot_mean': float(bas[:, 0].mean()), 'zero_shot_sd': float(bas[:, 0].std()),
            'transductive_mean': float(bas[:, 1].mean()), 'transductive_sd': float(bas[:, 1].std())})
        print(f'bcic k={k}: zero {bas[:,0].mean():.4f} trans {bas[:,1].mean():.4f}', flush=True)
    rng = np.random.default_rng(0)
    for frac in (0.25, 0.5, 1.0):
        ba = []
        for _ in range(3):
            sel = []
            for s in TRAIN:
                idx = tr_idx_all[subj[tr_idx_all] == s]
                for c in np.unique(y[idx]):
                    ic = idx[y[idx] == c]
                    n = max(8, int(round(len(ic) * frac)))
                    sel.append(rng.choice(ic, size=n, replace=False))
            tr_idx = np.sort(np.concatenate(sel))
            ba.append((balanced_accuracy_score(yva, fit_csp_svm(tr_idx).argmax(1)),
                       balanced_accuracy_score(yva, fit_tan_ea(tr_idx).argmax(1))))
        ba = np.array(ba)
        res['trial_fraction_curve'].append({
            'frac_trials': frac, 'n_reps': 3,
            'zero_shot_mean': float(ba[:, 0].mean()), 'zero_shot_sd': float(ba[:, 0].std()),
            'transductive_mean': float(ba[:, 1].mean()), 'transductive_sd': float(ba[:, 1].std())})
        print(f'bcic trials {frac}: zero {ba[:,0].mean():.4f} trans {ba[:,1].mean():.4f}', flush=True)
    return res


# ----------------------------------------------------------------------------- Zyma
def curve_zyma():
    from tools.zyma_calib_dev import clf as zclf, CACHE as ZCACHE, NW as ZNW, TRAIN as ZTRAIN, VAL as ZVAL
    d = np.load(ZCACHE)
    names = [str(x) for x in d['file_names']]
    X = np.concatenate([d['X_tan5_4s'], d['X_tan5_2s'], d['X_bp_rel']], 1)
    subj = np.repeat([int(nm.split('_')[0].replace('Subject', '')) for nm in names], ZNW)
    cond = np.repeat([int(nm.split('_')[1]) for nm in names], ZNW)
    y = (cond == 2).astype(int)
    trm = np.isin(subj, ZTRAIN)
    vam = np.isin(subj, ZVAL)
    print(f'zyma: train {trm.sum()} val {vam.sum()}', flush=True)

    def center(Xm, groups):
        out = Xm.copy()
        for s in np.unique(groups):
            m = groups == s
            out[m] = Xm[m] - Xm[m].mean(0)
        return out

    Xc = center(X, subj)
    Xvc = center(X[vam], subj[vam])
    rng = np.random.default_rng(20261115)
    res = {'dataset': 'Zyma', 'val': 'subjects 26–30 fixed (290 windows)',
           'x_unit': 'training subjects (00–25)', 'subject_curve': []}
    for k in (5, 10, 15, 20, 26):
        rows, rows_c = [], []
        for _ in range(5):
            pick = sorted(rng.choice(ZTRAIN, size=k, replace=False).tolist())
            tr = trm & np.isin(subj, pick)
            rows.append(balanced_accuracy_score(y[vam], zclf(3.0).fit(X[tr], y[tr]).predict(X[vam])))
            rows_c.append(balanced_accuracy_score(
                y[vam], zclf(3.0).fit(Xc[tr], y[tr]).predict(Xvc)))
        res['subject_curve'].append({
            'frac': k / len(ZTRAIN), 'k_subjects': k, 'n_reps': 5,
            'zero_shot_mean': float(np.mean(rows)), 'zero_shot_sd': float(np.std(rows)),
            'transductive_mean': float(np.mean(rows_c)), 'transductive_sd': float(np.std(rows_c))})
        print(f'zyma k={k}: base {np.mean(rows):.4f} center {np.mean(rows_c):.4f}', flush=True)
    return res


# ----------------------------------------------------------------------------- TUEV
def curve_tuev():
    from tools.tuev_scatter_eval import align, clf as tclf, BASE, MORPH, MORPH2
    b = np.load(BASE)
    y = b['y'].astype(int)
    fidx = b['file_idx'].astype(int)
    ws = np.array([str(s) for s in b['file_splits']])[fidx]
    tr, va = ws == 'train', ws == 'val'
    assert not (ws[tr | va] == 'test').any()
    Xm, _ = align(MORPH, 'X_morph', b)
    Xm2, _ = align(MORPH2, 'X_morph2', b)
    print(f'tuev: train {tr.sum()} val {va.sum()}', flush=True)
    rng = np.random.default_rng(20261115)
    files = np.unique(fidx[tr])
    res = {'dataset': 'TUEV', 'val': '73 val files fixed (15,662 windows)',
           'x_unit': 'training files (286)', 'file_frac_curve': []}
    perms = [rng.permutation(files) for _ in range(2)]
    for frac in (0.25, 0.5, 0.75, 1.0):
        ba = []
        for perm in perms:
            n = max(2, int(round(len(files) * frac)))
            sel = tr & np.isin(fidx, perm[:n].tolist())
            prob, cls = 0.0, None
            for Xf in (Xm, Xm2):
                m = tclf().fit(Xf[sel], y[sel])
                cls = m.classes_
                prob = prob + 0.5 * m.predict_proba(Xf[va])
            pred = cls[prob.argmax(1)]
            assert set(np.unique(pred)) <= set(np.unique(y[va])), '标签索引错位'
            ba.append(balanced_accuracy_score(y[va], pred))
        res['file_frac_curve'].append({
            'frac': frac, 'n_files': int(n), 'n_reps': 2,
            'zero_shot_mean': float(np.mean(ba)), 'zero_shot_sd': float(np.std(ba))})
        print(f'tuev frac={frac} (n={n}): {np.mean(ba):.4f}', flush=True)
    return res


# ----------------------------------------------------------------------------- TUAB
def curve_tuab():
    from sklearn.ensemble import HistGradientBoostingClassifier
    d = np.load('runs/exp154-tuab-rewindow-20261114/features_tuab.npz')
    X = np.concatenate([d['X_bp80'], d['X_se16'], d['X_slope16'],
                        d['X_tot16'].astype(np.float32)], 1)
    y = d['y'].astype(int)
    fidx = d['file_idx'].astype(int)
    fsplits = np.array([str(s) for s in d['file_split']])
    ws = fsplits[fidx]
    tr, va = ws == 'train', ws == 'val'
    assert not (ws[tr | va] == 'test').any()
    fpat = np.array([str(p) for p in d['file_patients']])
    flab = np.array([0 if str(v) == 'normal' else 1 for v in d['file_labels']])
    win_pat = fpat[fidx]
    val_files = np.where(fsplits == 'val')[0]
    train_patients = np.array(sorted(set(fpat[fsplits == 'train'].tolist())))
    print(f'tuab: train {tr.sum()} win / {len(train_patients)} patients; '
          f'val {va.sum()} win / {len(val_files)} files', flush=True)

    def hgb():
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                              class_weight='balanced', random_state=20261114)

    def rec_ba(prob_va):
        fp = np.array([prob_va[fidx[va] == f].mean() for f in val_files])
        return balanced_accuracy_score(flab[val_files], (fp > 0.5).astype(int))

    def center_by_patient(Xm):
        out = Xm.copy()
        for p in np.unique(win_pat[tr | va]):      # 只对 train/val 患者做，绝不整形 test 特征
            m = win_pat == p
            out[m] = Xm[m] - Xm[m].mean(0)
        return out

    Xc = center_by_patient(X)
    order = np.random.default_rng(20261115).permutation(train_patients)
    res = {'dataset': 'TUAB', 'val': '522 val recordings fixed (recording BA)',
           'x_unit': 'training patients (1,660)', 'output_unit': 'recording', 'patient_frac_curve': []}
    for frac in (0.25, 0.5, 0.75, 1.0):
        n = max(20, int(round(len(train_patients) * frac)))
        keep = set(order[:n].tolist())
        sel = tr & np.isin(win_pat, list(keep))
        ba = rec_ba(hgb().fit(X[sel], y[sel]).predict_proba(X[va])[:, 1])
        bac = rec_ba(hgb().fit(Xc[sel], y[sel]).predict_proba(Xc[va])[:, 1])
        res['patient_frac_curve'].append({'frac': frac, 'n_patients': int(n),
                                          'zero_shot_mean': float(ba), 'transductive_mean': float(bac)})
        print(f'tuab frac={frac} (n={n}): zero {ba:.4f} center {bac:.4f}', flush=True)
    return res


# ----------------------------------------------------------------------------- HMC
def curve_hmc():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from tools.hmc_optimize import csbrain_split
    d = np.load('runs/exp106-hmc-featcache-20261113/hmc_features.npz')
    X = d['X'].astype(np.float32)
    y = d['y'].astype(int)
    subj = d['subj'].astype(int)
    epoch = d['epoch'].astype(int)
    subjects = [str(s) for s in d['subjects']]
    TR, VL, _TE = csbrain_split(subjects)
    split = np.array([('train' if subjects[s] in TR else 'val' if subjects[s] in VL else 'test')
                      for s in subj])
    tr, va = split == 'train', split == 'val'
    assert not (split[tr | va] == 'test').any()
    key = {(s, e): i for i, (s, e) in enumerate(zip(subj, epoch))}
    prev1 = np.array([key.get((s, e - 1), i) for i, (s, e) in enumerate(zip(subj, epoch))])
    next1 = np.array([key.get((s, e + 1), i) for i, (s, e) in enumerate(zip(subj, epoch))])
    base24 = X[:, :24]
    eps = 1e-20
    delta, theta, alpha, beta = X[:, 0:4], X[:, 4:8], X[:, 8:12], X[:, 12:16]
    ratios = np.concatenate([theta / (alpha + eps), alpha / (beta + eps),
                             (delta + theta) / (alpha + beta + eps)], axis=1)
    F = np.concatenate([base24, ratios, base24[prev1], base24[next1]], axis=1).astype(np.float32)
    train_subjects = sorted(TR)
    print(f'hmc: train {tr.sum()} / val {va.sum()} epochs; features {F.shape[1]}', flush=True)

    def hgb():
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
                                              class_weight='balanced', random_state=20261114)

    Fc = F.copy()
    for s in np.unique(subj[tr | va]):             # 只对 train/val 被试做
        m = subj == s
        Fc[m] = F[m] - F[m].mean(0)
    order = np.random.default_rng(20261115).permutation(train_subjects)
    res = {'dataset': 'HMC', 'val': '25 val patients fixed (epoch BA)',
           'x_unit': 'training patients (100)', 'output_unit': 'epoch', 'patient_frac_curve': []}
    for frac in (0.25, 0.5, 0.75, 1.0):
        n = max(5, int(round(len(train_subjects) * frac)))
        keep = set(order[:n].tolist())
        sel = tr & np.isin(subj, [subjects.index(s) for s in keep])
        ba = balanced_accuracy_score(y[va], hgb().fit(F[sel], y[sel]).predict(F[va]))
        bac = balanced_accuracy_score(y[va], hgb().fit(Fc[sel], y[sel]).predict(Fc[va]))
        res['patient_frac_curve'].append({'frac': frac, 'n_patients': int(n),
                                          'zero_shot_mean': float(ba), 'transductive_mean': float(bac)})
        print(f'hmc frac={frac} (n={n}): zero {ba:.4f} center {bac:.4f}', flush=True)
    return res


# ----------------------------------------------------------------------------- TDBrain
def curve_tdbrain():
    """只用 train(343) 内部切分；**绝不使用已有 eval(147)**；5 次不同的内部 val 切分。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    d = np.load('runs/exp108-tdbrain-tan-cache-20261113/bp130.npz')
    X = d['X'].astype(np.float64)
    y = d['y'].astype(int)
    tr = d['tr'].astype(int)
    te = d['te'].astype(int)
    assert len(set(tr.tolist()) & set(te.tolist())) == 0
    print(f'tdbrain: train-only {len(tr)} subjects; existing eval {len(te)} untouched', flush=True)
    fracs = (0.25, 0.5, 0.75, 1.0)
    vals = {f: [] for f in fracs}
    for rep in range(5):
        rng = np.random.default_rng(20261115 + rep)
        val_idx, pool_idx = [], []
        for c in np.unique(y[tr]):
            idx = tr[y[tr] == c].copy()
            rng.shuffle(idx)
            k = int(round(len(idx) * 0.25))
            val_idx.extend(idx[:k].tolist()); pool_idx.extend(idx[k:].tolist())
        val_idx = np.array(sorted(val_idx)); pool_idx = np.array(sorted(pool_idx))
        order = rng.permutation(pool_idx)
        for frac in fracs:
            n = max(20, int(round(len(pool_idx) * frac)))
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced'))
            clf.fit(X[order[:n]], y[order[:n]])
            vals[frac].append(balanced_accuracy_score(y[val_idx], clf.predict(X[val_idx])))
    res = {'dataset': 'TDBrain', 'val': 'internal 25% of train subjects (existing eval untouched)',
           'x_unit': 'training subjects (train split only)', 'patient_frac_curve': []}
    for frac in fracs:
        v = np.array(vals[frac])
        res['patient_frac_curve'].append({'frac': frac, 'n_reps': 5,
                                          'zero_shot_mean': float(v.mean()),
                                          'zero_shot_sd': float(v.std())})
        print(f'tdbrain frac={frac}: {v.mean():.4f} ± {v.std():.4f}', flush=True)
    return res


# ----------------------------------------------------------------------------- TUSL
def curve_tusl():
    """只用 split.json 的 **train patients**；8 个 test 患者不进入（test 已用过）；5 次患者级内部切分。

    本仓库 .venv 没有 edfio，这里用 mne 读 EDF；特征与 tusl_rf 同口径（5 频带 × 19 导 log bandpower）。
    """
    import mne
    from scipy.signal import welch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    BASE = Path('/home/argonaut/DataDisk/Epolepsy/TUSL/edf')
    CH = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8",
          "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ"]
    BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
    CLS = {'bckg': 0, 'slow': 1, 'seiz': 2}
    rows = []
    for tse in sorted(BASE.rglob('*.tse')):
        edf = tse.with_name(tse.name.rsplit('_', 1)[0] + '.edf')
        if not edf.exists():
            continue
        for line in tse.read_text(errors='ignore').splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[2] in CLS:
                rows.append({'edf': edf, 'start': float(parts[0]), 'stop': float(parts[1]),
                             'y': CLS[parts[2]]})
    by_edf = {}
    for r in rows:
        by_edf.setdefault(r['edf'], []).append(r)
    Xs, ys, ps = [], [], []
    for edf, rs in sorted(by_edf.items()):
        raw = mne.io.read_raw_edf(str(edf), preload=True, verbose='ERROR')
        labels = [c.replace('EEG ', '').split('-')[0].strip().upper() for c in raw.ch_names]
        idx = [labels.index(c) if c in labels else None for c in CH]
        if any(i is None for i in idx):
            continue
        data = raw.get_data(picks=[i for i in idx])
        fs = float(raw.info['sfreq'])
        pat_id = edf.parts[-4]
        for r in rs:
            a, b = int(round(r['start'] * fs)), int(round(r['stop'] * fs))
            seg = data[:, a:b]
            if seg.shape[1] < int(fs):
                continue
            f, pw = welch(seg, fs=fs, nperseg=min(512, seg.shape[1]), axis=-1)
            feat = np.empty((len(BANDS), len(CH)), dtype=np.float32)
            for bi, (lo, hi) in enumerate(BANDS):
                m = (f >= lo) & (f < hi)
                feat[bi] = np.log10(pw[:, m].mean(-1) + 1e-12)
            Xs.append(feat.reshape(-1)); ys.append(r['y']); ps.append(pat_id)
    F = np.stack(Xs); yy = np.array(ys); pp = np.array(ps)
    split = json.load(open('runs/exp084-tusl-pilot-20261113/split.json'))
    train_p, test_p = set(split['train_patients']), set(split['test_patients'])
    assert not (train_p & test_p)
    keep = np.array([p in train_p for p in pp])
    F, yy, pp = F[keep], yy[keep], pp[keep]
    pats = sorted(set(pp.tolist()))
    print(f'tusl: segments {len(F)} / train patients {len(pats)} (test patients excluded)', flush=True)
    fracs = (0.25, 0.5, 0.75, 1.0)
    vals = {f: [] for f in fracs}
    for rep in range(5):
        rng = np.random.default_rng(20261115 + rep)
        order = rng.permutation(pats)
        n_val = max(2, int(round(len(pats) * 0.25)))
        val_p = set(order[:n_val].tolist()); pool_p = order[n_val:]
        vam = np.isin(pp, list(val_p))
        for frac in fracs:
            n = max(3, int(round(len(pool_p) * frac)))
            trm = np.isin(pp, list(set(pool_p[:n].tolist())))
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced'))
            clf.fit(F[trm], yy[trm])
            vals[frac].append(balanced_accuracy_score(yy[vam], clf.predict(F[vam])))
    res = {'dataset': 'TUSL', 'val': 'internal 25% of train patients (8 test patients excluded)',
           'x_unit': 'training patients (train split only)', 'patient_frac_curve': []}
    for frac in fracs:
        v = np.array(vals[frac])
        res['patient_frac_curve'].append({'frac': frac, 'n_reps': 5,
                                          'zero_shot_mean': float(v.mean()),
                                          'zero_shot_sd': float(v.std())})
        print(f'tusl frac={frac}: {v.mean():.4f} ± {v.std():.4f}', flush=True)
    return res


# ----------------------------------------------------------------------------- SEED
def curve_seed():
    """SEED 3 类；只用 G-dev 11 被试（按文件名前缀排序前 11），E-test 4 被试不进入。

    特征：每 trial 的 5 频带 × 62 导 log bandpower（310 维）；trial 级样本；
    曲线轴 = 训练被试数；每个 k 取 5 个随机被试子集。
    """
    import glob
    import scipy.io as sio
    from scipy.signal import welch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    EDF = Path('/home/argonaut/DataDisk/Emotion/SEED dataset/Preprocessed_EEG')
    LAB = Path('/home/argonaut/DataDisk/Emotion/SEED dataset/label.mat')
    BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
    files = sorted(glob.glob(str(EDF / '*.mat')))
    prefixes = sorted({Path(f).stem.rsplit('_', 1)[0] for f in files})
    gdev = set(prefixes[:11])                      # 前 11 = G-dev；后 4 = E-test（不读）
    lab = sio.loadmat(str(LAB))['label'].ravel().astype(int)
    cls = sorted(set(lab.tolist()))
    lab_id = {v: i for i, v in enumerate(cls)}
    X, y, subj = [], [], []
    for f in files:
        pre = Path(f).stem.rsplit('_', 1)[0]
        if pre not in gdev:
            continue
        d = sio.loadmat(f)
        keys = [k for k in d if not k.startswith('__')]
        keys.sort(key=lambda k: int(''.join(c for c in k if c.isdigit()) or 0))
        for ti, k in enumerate(keys):
            x = d[k].astype(np.float32)
            f_, p_ = welch(x, fs=200.0, nperseg=1024, noverlap=512, axis=-1)
            feats = []
            for lo, hi in BANDS:
                m = (f_ >= lo) & (f_ < hi)
                feats.append(np.log10(p_[:, m].mean(-1) + 1e-12))
            X.append(np.stack(feats, 0).reshape(-1)); y.append(lab_id[int(lab[ti])]); subj.append(pre)
    X = np.stack(X); y = np.array(y); subj = np.array(subj)
    print(f'seed: trials {len(X)} / subjects {len(set(subj.tolist()))} (G-dev only, E-test excluded)',
          flush=True)
    pats = sorted(set(subj.tolist()))
    fracs = (0.25, 0.5, 0.75, 1.0)
    vals = {f: [] for f in fracs}
    for rep in range(5):
        rng = np.random.default_rng(20261115 + rep)
        order = rng.permutation(pats)
        n_val = max(2, int(round(len(pats) * 0.25)))
        val_p = set(order[:n_val].tolist()); pool_p = order[n_val:]
        vam = np.isin(subj, list(val_p))
        for frac in fracs:
            n = max(2, int(round(len(pool_p) * frac)))
            trm = np.isin(subj, list(set(pool_p[:n].tolist())))
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))
            clf.fit(X[trm], y[trm])
            vals[frac].append(balanced_accuracy_score(y[vam], clf.predict(X[vam])))
    res = {'dataset': 'SEED', 'val': 'internal 25% of G-dev subjects (E-test excluded)',
           'x_unit': 'training subjects (G-dev only)', 'patient_frac_curve': []}
    for frac in fracs:
        v = np.array(vals[frac])
        res['patient_frac_curve'].append({'frac': frac, 'n_reps': 5,
                                          'zero_shot_mean': float(v.mean()),
                                          'zero_shot_sd': float(v.std())})
        print(f'seed frac={frac}: {v.mean():.4f} ± {v.std():.4f}', flush=True)
    return res


# ----------------------------------------------------------------------------- ADFTD
def curve_adftd():
    """ADFTD 3 类；只用 70% train 被试（61 人），27 人 test 不进入（test 已用过）。"""
    from tools.adftd_rf import subjects, GROUP, read_feats
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    items = subjects()
    train = []
    for g in sorted(GROUP.values()):
        gs = sorted([it for it in items if it['group'] == g], key=lambda x: x['sid'])
        k = max(1, int(round(len(gs) * 0.7)))
        train += gs[:k]
    print(f'adftd: train subjects {len(train)} (test 27 excluded)', flush=True)
    X, y, sid = [], [], []
    for i, it in enumerate(train):
        F = read_feats(it['path'])                 # (n_seg, 5, 19)
        X.append(F.mean(axis=0).reshape(-1))       # 被试级 = 段平均 bandpower (95)
        y.append(it['group']); sid.append(it['sid'])
        if (i + 1) % 20 == 0:
            print(f'  adftd read {i+1}/{len(train)}', flush=True)
    X = np.stack(X); y = np.array(y); sid = np.array(sid)
    pats = sorted(set(sid.tolist()))
    fracs = (0.25, 0.5, 0.75, 1.0)
    vals = {f: [] for f in fracs}
    for rep in range(5):
        rng = np.random.default_rng(20261115 + rep)
        order = rng.permutation(pats)
        n_val = max(3, int(round(len(pats) * 0.25)))
        val_p = set(order[:n_val].tolist()); pool_p = order[n_val:]
        vam = np.isin(sid, list(val_p))
        for frac in fracs:
            n = max(3, int(round(len(pool_p) * frac)))
            trm = np.isin(sid, list(set(pool_p[:n].tolist())))
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))
            clf.fit(X[trm], y[trm])
            vals[frac].append(balanced_accuracy_score(y[vam], clf.predict(X[vam])))
    res = {'dataset': 'ADFTD', 'val': 'internal 25% of train subjects (test 27 excluded)',
           'x_unit': 'training subjects (train split only)', 'patient_frac_curve': []}
    for frac in fracs:
        v = np.array(vals[frac])
        res['patient_frac_curve'].append({'frac': frac, 'n_reps': 5,
                                          'zero_shot_mean': float(v.mean()),
                                          'zero_shot_sd': float(v.std())})
        print(f'adftd frac={frac}: {v.mean():.4f} ± {v.std():.4f}', flush=True)
    return res


# ----------------------------------------------------------------------------- plot
def plot_all(allres: dict, out_png: Path):
    from tools.plot_style import standard_grid
    panels = []
    def add(ds, title, curve_key, extra_key=None):
        r = allres.get(ds)
        if not r:
            return
        pts = r[curve_key]
        series = []
        zsd = [p.get('zero_shot_sd') for p in pts]
        series.append({'x': [p['frac'] for p in pts],
                       'y': [p['zero_shot_mean'] for p in pts],
                       'yerr': zsd if all(v is not None for v in zsd) else None,
                       'style': 'zero_shot'})
        if all('transductive_mean' in p for p in pts):
            tsd = [p.get('transductive_sd') for p in pts]
            series.append({'x': [p['frac'] for p in pts],
                           'y': [p['transductive_mean'] for p in pts],
                           'yerr': tsd if all(v is not None for v in tsd) else None,
                           'style': 'transductive'})
        panels.append({'title': title, 'series': series})

    add('bcic', 'BCIC-IV-2a (trial)', 'subject_curve')
    add('tuev', 'TUEV (window)', 'file_frac_curve')
    add('zyma', 'Zyma (window)', 'subject_curve')
    add('tuab', 'TUAB (recording)', 'patient_frac_curve')
    add('hmc', 'HMC (epoch)', 'patient_frac_curve')
    add('tdbrain', 'TDBrain (subject)', 'patient_frac_curve')
    add('tusl', 'TUSL (segment)', 'patient_frac_curve')
    add('seed', 'SEED (trial)', 'patient_frac_curve')
    add('adftd', 'ADFTD (subject)', 'patient_frac_curve')
    standard_grid(panels, out_png, ncols=3, ylim=(0.16, 0.94),
                  yticks=[0.2, 0.4, 0.6, 0.8],
                  xlabel='training data fraction', ylabel='BA', dodge=0.016)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='all',
                    help="all 或逗号分隔：bcic,zyma,tuev,tuab,hmc,tdbrain,tusl")
    ap.add_argument('--out', required=True)
    ap.add_argument('--plot', default=None)
    ap.add_argument('--merge', default=None, help='复用已有 curves.json 的其余数据集')
    args = ap.parse_args(argv)
    t0 = time.time()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    res = {}
    funcs = {'bcic': curve_bcic, 'zyma': curve_zyma, 'tuev': curve_tuev,
             'tuab': curve_tuab, 'hmc': curve_hmc, 'tdbrain': curve_tdbrain,
             'tusl': curve_tusl, 'seed': curve_seed, 'adftd': curve_adftd}
    names = list(funcs) if args.dataset == 'all' else [x.strip() for x in args.dataset.split(',')]
    if args.merge:
        prev = json.loads(Path(args.merge).read_text(encoding='utf-8'))
        for k, v in prev.items():
            if k != 'elapsed_s':
                res[k] = v
    for nm in names:
        res[nm] = funcs[nm]()
    res['elapsed_s'] = round(time.time() - t0, 1)
    (out / 'curves.json').write_text(json.dumps(res, indent=1, ensure_ascii=False) + '\n',
                                     encoding='utf-8')
    if args.plot:
        plot_all(res, Path(args.plot))
    print('wrote', out / 'curves.json', '| elapsed', res['elapsed_s'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
