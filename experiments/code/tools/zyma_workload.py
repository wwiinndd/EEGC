#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zyma_workload.py — Zyma Workload（PhysioNet eegmat 1.0.0）**预注册正式协议**。

数据集：`DataDisk/Mental load/eeg-during-mental-arithmetic-tasks-1.0.0/`（36 被试 × 2 文件，
rest = `Subject*_1.edf`，mentalArithmetic = `Subject*_2.edf`；21 通道 = 19 EEG + A2-A1 + ECG，
500 Hz；只用 19 EEG）。与 Uni-NTFM/NeuroLM 的 “Workload (Zyma 2019)” 同一数据集。

## 预注册（跑之前写死，见 notes/zyma-workload-check-2026-11-13.md §4）

1. **窗口**：2 s、50% 重叠（hop 1 s）；每条件取**前 60 s**（rest 时长 80–188 s，截断消时长不均）；
2. **split**：train = sub-00…25，val = sub-26…30，**test = sub-31…35 只跑一次**；
   另报 LOSO 作为稳定性检查（**不参与任何选择**）：LOSO-31（sub-00…30，干净）与
   LOSO-36（sub-00…35，预注册里的稳定性口径，仅参考）；
3. **特征**（四种特征集，见 `FEATURE_SETS`）：
   - `bp95`：Welch 5 频带 log 功率（19×5=95）；
   - `bp247`：bp95 + 逐导相对功率（95）+ 频带比（θ/α、α/β、(δ+θ)/(α+β) = 57）；
   - `tan5`：5 个频带的分频带协方差切空间（每 band 190 维 → 950）；
   - `bp247_tan5`：拼接（1197）；
4. **模型**：StandardScaler + logreg(C=1, balanced) / LDA(lsqr, shrinkage auto)；
5. **选择**：只按 **val 的文件级 BA** 在 4×2 组合里选一个；选中后在 **train+val** 上重训，
   对 test 只预测一次；
6. **聚合**：文件级 = 该文件全部窗概率均值 → argmax；窗口级指标只作次要报告；
7. **指标**：BA / AUC / Kappa / wF1 / 逐类 recall / 混淆矩阵；test 报 bootstrap（文件级，2000 次）。

用法：`uv run --extra science python tools/zyma_workload.py --out runs/<rid>/zyma.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = Path('/home/argonaut/DataDisk/Mental load/eeg-during-mental-arithmetic-tasks-1.0.0')
FS = 500.0
WIN_S, HOP_S, DUR_S = 2.0, 1.0, 60.0
CH = ['Fp1', 'Fp2', 'F3', 'F4', 'F7', 'F8', 'T3', 'T4', 'C3', 'C4',
      'T5', 'T6', 'P3', 'P4', 'O1', 'O2', 'Fz', 'Cz', 'Pz']
BANDS = [('delta', 1.0, 4.0), ('theta', 4.0, 8.0), ('alpha', 8.0, 13.0),
         ('beta', 13.0, 30.0), ('gamma', 30.0, 45.0)]
TRAIN = list(range(0, 26))
VAL = list(range(26, 31))
TEST = list(range(31, 36))
FEATURE_SETS = ['bp95', 'bp247', 'tan5', 'bp247_tan5']
MODELS = ['logreg', 'lda']


def read_segment(path: Path) -> np.ndarray:
    """读 EDF，取 19 EEG，返回前 60 s（float64，(19, T)）。"""
    import mne
    raw = mne.io.read_raw_edf(str(path), preload=True, verbose='ERROR')
    want = {c: f'EEG {c}' for c in CH}
    idx = []
    for c in CH:
        name = want[c]
        if name not in raw.ch_names:
            hits = [n for n in raw.ch_names if n.strip().upper() == name.upper()
                    or n.strip().upper().endswith(' ' + c.upper())]
            if not hits:
                raise RuntimeError(f'{path.name}: 找不到通道 {c}; 现有 {raw.ch_names}')
            name = hits[0]
        idx.append(raw.ch_names.index(name))
    x = raw.get_data(picks=idx) * 1e6  # V → µV（数值尺度，不影响结论）
    assert x.shape[0] == 19, x.shape
    n = int(DUR_S * FS)
    if x.shape[1] < n:
        # rest 最短 80 s，理论上不会发生；仍按最短可用截断并记录
        n = x.shape[1]
    return x[:, :n]


def welch_bandpower(windows: np.ndarray) -> np.ndarray:
    """(n,19,1000) → 5 频带功率 (n,5,19)。"""
    f, pxx = welch(windows, fs=FS, nperseg=int(FS), noverlap=int(FS) // 2, axis=-1)
    out = np.empty((windows.shape[0], len(BANDS), windows.shape[1]))
    for b, (_, lo, hi) in enumerate(BANDS):
        m = (f >= lo) & (f < hi)
        out[:, b, :] = pxx[:, :, m].sum(axis=-1)
    return out


def tangent(covs: np.ndarray) -> np.ndarray:
    """(n,ch,ch) 对称正定 → 切空间向量（上三角，off-diag ×√2）。"""
    n, ch, _ = covs.shape
    iu = np.triu_indices(ch)
    w = np.full(len(iu[0]), np.sqrt(2.0))
    w[iu[0] == iu[1]] = 1.0  # 对角不缩放
    out = np.empty((n, len(iu[0])))
    for i in range(n):
        c = covs[i]
        ev, evec = np.linalg.eigh(c)
        logc = (evec * np.log(np.maximum(ev, 1e-12))) @ evec.T
        out[i] = logc[iu] * w
    return out


def block_cov(x: np.ndarray) -> np.ndarray:
    """(n,ch,T) → (n,ch,ch) 协方差（带 1e-6 岭）。"""
    n, ch, t = x.shape
    t = t - 1
    z = x - x.mean(axis=-1, keepdims=True)
    covs = np.einsum('nct,ndt->ncd', z, z) / t
    reg = 1e-6 * np.maximum(np.trace(covs, axis1=1, axis2=2) / ch, 1e-20)  # 相对岭
    covs += reg[:, None, None] * np.eye(ch)[None]
    return covs


def features(seg: np.ndarray) -> dict[str, np.ndarray]:
    """(19,T) → 各特征集矩阵。"""
    win, hop = int(WIN_S * FS), int(HOP_S * FS)
    starts = list(range(0, seg.shape[1] - win + 1, hop))
    starts = [s for s in starts if s + win <= seg.shape[1]]
    w = np.stack([seg[:, s:s + win] for s in starts]).astype(np.float64)
    bp = welch_bandpower(w)                     # (n,5,19)
    logbp = np.log10(np.maximum(bp, 1e-20)).transpose(0, 2, 1).reshape(len(starts), -1)
    total = bp.sum(axis=1, keepdims=True)
    rel = (bp / np.maximum(total, 1e-20)).transpose(0, 2, 1).reshape(len(starts), -1)
    d, th, al, be = bp[:, 0], bp[:, 1], bp[:, 2], bp[:, 3]
    eps = 1e-20
    ratios = np.stack([th / (al + eps), al / (be + eps), (d + th) / (al + be + eps)],
                      axis=-1).transpose(0, 2, 1).reshape(len(starts), -1)
    bp247 = np.concatenate([logbp, rel, ratios], axis=1)
    tans = []
    for _, lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype='bandpass', fs=FS, output='sos')
        fb = sosfiltfilt(sos, seg, axis=1)
        fw = np.stack([fb[:, s:s + win] for s in starts])
        tans.append(tangent(block_cov(fw)))
    tan5 = np.concatenate(tans, axis=1)
    return {
        'bp95': logbp,
        'bp247': bp247,
        'tan5': tan5,
        'bp247_tan5': np.concatenate([bp247, tan5], axis=1),
    }


def clf(kind: str):
    if kind == 'logreg':
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced'))
    return make_pipeline(StandardScaler(),
                         LDA(solver='lsqr', shrinkage='auto'))


def metrics(y, p, prob=None) -> dict:
    out = {
        'n': int(len(y)),
        'ba': float(balanced_accuracy_score(y, p)),
        'kappa': float(cohen_kappa_score(y, p)),
        'weighted_f1': float(f1_score(y, p, average='weighted')),
        'macro_f1': float(f1_score(y, p, average='macro')),
        'recall': [float(recall_score(y, p, labels=[k], average='macro', zero_division=0))
                   for k in (0, 1)],
        'confusion': confusion_matrix(y, p, labels=[0, 1]).tolist(),
    }
    if prob is not None and len(set(np.asarray(y).tolist())) > 1:
        out['auc'] = float(roc_auc_score(y, prob))
    return out


def fit_eval(train_mask, eval_mask, feats, labels, model):
    m = clf(model)
    m.fit(feats[train_mask], labels[train_mask])
    return m.predict_proba(feats[eval_mask])[:, 1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--recompute', action='store_true', help='忽略特征缓存，重读 EDF')
    args = ap.parse_args(argv)
    t0 = time.time()

    cache_path = Path(args.out).parent / 'features.npz'
    if cache_path.exists() and not args.recompute:
        d = np.load(cache_path)
        names = [k[2:] for k in d.files if k.startswith('X_')]
        fnames = [str(x) for x in d['file_names']]
        meta = []
        per_file = {}
        offsets = {}
        parsed = []
        for i, fn in enumerate(fnames):
            stem = Path(fn).stem
            subj = int(stem.split('_')[0].replace('Subject', ''))
            cond = int(stem.split('_')[1])
            nw = int(d['file_nwin'][i])
            parsed.append((subj, cond, nw))
            meta.append({'file': fn, 'subject': subj, 'cond': cond, 'n_windows': nw,
                         'seconds': float((nw - 1) * HOP_S + WIN_S)})
        start = 0
        for i, (subj, cond, nw) in enumerate(parsed):
            per_file[(subj, cond)] = {name: d['X_' + name][start:start + nw] for name in names}
            start += nw
        print('loaded feature cache', cache_path, flush=True)
    else:
        files = sorted(DATA.glob('Subject*.edf'))
        assert len(files) == 72, len(files)
        per_file = {}   # (subj, cond) -> dict of feature arrays
        meta = []
        for k, p in enumerate(files):
            stem = p.stem  # SubjectNN_C
            subj = int(stem.split('_')[0].replace('Subject', ''))
            cond = int(stem.split('_')[1])
            seg = read_segment(p)
            feats = features(seg)
            per_file[(subj, cond)] = feats
            meta.append({'file': p.name, 'subject': subj, 'cond': cond,
                         'n_windows': int(feats['bp95'].shape[0]), 'seconds': seg.shape[1] / FS})
            print(f'[{k + 1}/{len(files)}] {p.name} subj={subj:02d} cond={cond} '
                  f'wins={feats["bp95"].shape[0]}', flush=True)

    subjects = np.array([m['subject'] for m in meta])
    labels_file = np.array([1 if m['cond'] == 2 else 0 for m in meta])
    n_win = np.array([m['n_windows'] for m in meta])
    win_owner = np.repeat(np.arange(len(meta)), n_win)
    win_label = labels_file[win_owner]
    subj_file = subjects

    def window_feats(name):
        return np.concatenate([per_file[(m['subject'], m['cond'])][name] for m in meta], axis=0)

    def file_probs(model, name, mask_fit, mask_eval):
        X = window_feats(name)
        mf = np.repeat(mask_fit, n_win)
        me = np.repeat(mask_eval, n_win)
        p_win = fit_eval(mf, me, X, win_label, model)   # 只含 me=True 的窗
        owner_eval = win_owner[me]
        files_eval = np.where(mask_eval)[0]
        out = np.array([p_win[owner_eval == i].mean() for i in files_eval])
        return out, p_win

    result = {'schema': 'zyma_workload/v1', 'dataset': 'Zyma Workload (PhysioNet eegmat 1.0.0)',
              'protocol': {'fs': FS, 'window_s': WIN_S, 'hop_s': HOP_S, 'dur_s': DUR_S,
                           'train': TRAIN, 'val': VAL, 'test': TEST,
                           'feature_sets': FEATURE_SETS, 'models': MODELS,
                           'selection': 'val file-level BA; refit on train+val; test once'},
              'files': meta}

    if not cache_path.exists() or args.recompute:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            **{f'X_{name}': window_feats(name) for name in FEATURE_SETS},
            win_owner=win_owner, win_label=win_label, file_label=labels_file,
            file_subject=subj_file, file_nwin=n_win,
            file_names=np.array([m['file'] for m in meta]))
        print('cached', cache_path, flush=True)

    m_train = np.isin(subj_file, TRAIN)
    m_val = np.isin(subj_file, VAL)
    m_test = np.isin(subj_file, TEST)
    m_fit = m_train | m_val

    # ---- 选择：只用 val ----
    table = []
    for fs_name in FEATURE_SETS:
        for model in MODELS:
            pv, _ = file_probs(model, fs_name, m_train, m_val)
            yv = labels_file[m_val]
            b = float(balanced_accuracy_score(yv, (pv >= .5).astype(int)))
            table.append({'features': fs_name, 'model': model, 'val_ba': b,
                          'val_auc': float(roc_auc_score(yv, pv))})
            print(f'  val {fs_name:12s} {model:6s} BA={b:.4f}', flush=True)
    result['selection_table'] = table
    best = max(table, key=lambda r: (r['val_ba'], -table.index(r)))
    result['selected'] = best
    print('SELECTED', best, flush=True)

    # ---- test（一次）----
    pt, w_t = file_probs(best['model'], best['features'], m_fit, m_test)
    yt = labels_file[m_test]
    result['test'] = metrics(yt, (pt >= .5).astype(int), pt)
    result['test']['per_file'] = [
        {'file': meta[i]['file'], 'subject': int(subj_file[i]), 'y': int(labels_file[i]),
         'p': float(pt[j])} for j, i in enumerate(np.where(m_test)[0])]
    # 窗口级（次要）
    result['test']['window_level'] = metrics(win_label[np.repeat(m_test, n_win)],
                                             (w_t >= .5).astype(int), w_t)
    # bootstrap（文件级）
    rng = np.random.default_rng(20261113)
    boot = []
    for _ in range(2000):
        idx = rng.integers(0, len(yt), len(yt))
        if len(set(yt[idx].tolist())) < 2:
            continue
        boot.append(balanced_accuracy_score(yt[idx], (pt[idx] >= .5).astype(int)))
    boot = np.array(boot)
    result['test']['ba_ci95'] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    print('TEST', result['test']['ba'], result['test']['ba_ci95'], flush=True)

    # ---- LOSO 稳定性（不参与选择）----
    loso = {}
    for tag, pool in (('loso31', list(range(0, 31))), ('loso36', list(range(0, 36)))):
        if len(meta) != 72:
            loso[tag] = None
            continue
        acc, sub_detail = [], []
        y_all, p_all = [], []
        for s in pool:
            m_tr = np.isin(subj_file, [x for x in pool if x != s])
            m_te = subj_file == s
            p, _ = file_probs(best['model'], best['features'], m_tr, m_te)
            if m_tr.sum() == 0:
                continue
            y_all.extend(labels_file[m_te].tolist())
            p_all.extend(p.tolist())
            acc.append(float(balanced_accuracy_score(labels_file[m_te], (p >= .5).astype(int))))
            sub_detail.append({'subject': int(s), 'p_rest': float(p[0]), 'p_task': float(p[1]),
                               'ba': acc[-1]})
            print(f'  {tag} subj={s:02d} BA={acc[-1]:.4f}', flush=True)
        y_all, p_all = np.array(y_all), np.array(p_all)
        loso[tag] = {'ba': float(balanced_accuracy_score(y_all, (p_all >= .5).astype(int))),
                     'per_subject': sub_detail,
                     'auc': float(roc_auc_score(y_all, p_all)),
                     'subject_ba_mean': float(np.mean(acc)),
                     'subject_ba_std': float(np.std(acc)),
                     'n_subjects': len(pool)}
        print(tag, loso[tag], flush=True)
    result['loso'] = loso

    result['runtime_s'] = round(time.time() - t0, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    print('wrote', args.out, 'in', result['runtime_s'], 's', flush=True)


if __name__ == '__main__':
    main()
