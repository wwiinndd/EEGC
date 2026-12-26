#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_spatial_dev.py — ADFTD 第六轮：空间滤波（CAR / Laplacian）+ 被试内 z，并开 2 类副线（dev-only）。

背景：ADFTD 的 dev 最好是「原始参考 + 被试内 z ⊕ mean + logreg」LOSO **.6601**（嵌套复核通过）。
TUSL 的纵向双极在 ADFTD 上失败（bip .5258）。本轮按"空间滤波 + 被试内归一"的方向系统试：
  1. 空间滤波：`ref`（基线）/ `car`（平均参考）/ `lap`（小 Laplacian：减邻居均值）；
  2. 特征固定 = 5 带 log bandpower 的 zsubj ⊕ mean（每被试 190 维）；分类器 logreg；
  3. 划分：70/30（同 adftd_rf）+ LOSO(88) + 嵌套 LOSO（内层 5 折选 {ref,car,lap}）；
  4. **2 类副线（单列，不与 3 类混表）**：A vs C（36+29 = 65 人），同特征，
     70/30 与 LOSO，报 BA/Kappa/wF1。**test 不参与**。
用法：`.venv/bin/python tools/adftd_spatial_dev.py --out runs/<rid>/adftd_spatial.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, FS_TGT, split_7030  # noqa: E402
from adftd_rf import BANDS, CH, subjects  # noqa: E402

NEIGH = {
    "Fp1": ["Fp2", "F3", "F7"], "Fp2": ["Fp1", "F4", "F8"],
    "F3": ["Fp1", "F7", "C3", "Fz"], "F4": ["Fp2", "F8", "C4", "Fz"],
    "C3": ["F3", "T3", "P3", "Cz"], "C4": ["F4", "T4", "P4", "Cz"],
    "P3": ["C3", "T5", "O1", "Pz"], "P4": ["C4", "T6", "O2", "Pz"],
    "O1": ["P3", "T5"], "O2": ["P4", "T6"],
    "F7": ["Fp1", "F3", "T3"], "F8": ["Fp2", "F4", "T4"],
    "T3": ["F7", "C3", "T5"], "T4": ["F8", "C4", "T6"],
    "T5": ["T3", "P3", "O1"], "T6": ["T4", "P4", "O2"],
    "Fz": ["F3", "F4", "Cz"], "Cz": ["C3", "C4", "Fz", "Pz"], "Pz": ["P3", "P4", "Cz"],
}


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


def spatial(data: np.ndarray, mode: str) -> np.ndarray:
    if mode == "ref":
        return data
    if mode == "car":
        return data - data.mean(axis=0, keepdims=True)
    idx = {c: i for i, c in enumerate(CH)}
    out = data.copy()
    for c, i in idx.items():
        nb = [idx[n] for n in NEIGH[c] if n in idx]
        out[i] = data[i] - data[nb].mean(axis=0)
    return out


def load_feats(path, mode: str) -> np.ndarray:
    import mne
    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    names = list(raw.ch_names)
    idx = [names.index(c) for c in CH if c in names]
    if len(idx) != len(CH):
        raise SystemExit(f"{path.name}: 缺导")
    raw.pick([names[i] for i in idx])
    raw.resample(FS_TGT, verbose="ERROR")
    data = raw.get_data().astype(np.float64)
    raw.close()
    data = spatial(data, mode)
    n = data.shape[1] // 256
    segs = data[:, : n * 256].reshape(len(CH), n, 256).transpose(1, 0, 2)
    f, p = welch(segs, fs=FS_TGT, nperseg=256, noverlap=0, axis=-1)
    A = np.empty((n, len(BANDS), len(CH)), dtype=np.float32)
    for b, (lo, hi) in enumerate(BANDS):
        A[:, b] = np.log10(p[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-20)
    mu = A.mean(axis=(0, 2), keepdims=True)
    sd = A.std(axis=(0, 2), keepdims=True) + 1e-9
    z = ((A - mu) / sd).mean(axis=0).reshape(-1)
    return np.concatenate([z, A.mean(axis=0).reshape(-1)])


def metrics(y, pred) -> dict:
    rec = recall_score(y, pred, labels=None, average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {str(k): float(v) for k, v in enumerate(rec)}}


def loso_pred(X, y) -> np.ndarray:
    pr = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pr[i] = int(clf().fit(X[m], y[m]).predict(X[i:i + 1])[0])
    return pr


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    items = subjects()
    ys = np.array([it["group"] for it in items])
    out = {"schema": "adftd_spatial_dev/v1",
           "scope": "ADFTD dev-only：3 类主表 + 2 类 A/C 副线（单列，不与 3 类混表）；无 test 评分",
           "protocol": {"segment": "1 s / 256 Hz", "features": "zsubj⊕mean（190 维）",
                        "spatial": ["ref", "car", "laplacian"], "clf": "logreg(C=1, balanced)"},
           "three_class": {}, "two_class": {}}
    # 3 类：ref / car / lap
    parts = {}
    for mode in ("ref", "car", "lap"):
        parts[mode] = np.stack([load_feats(it["path"], mode) for it in items])
        print(f"feats {mode} {parts[mode].shape}", flush=True)
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    losos = {}
    for mode, X in parts.items():
        r30 = metrics(ys[te], clf().fit(X[tr], ys[tr]).predict(X[te]))
        pl = loso_pred(X, ys)
        rl = metrics(ys, pl)
        out["three_class"][mode] = {"7030": r30, "loso": rl}
        losos[mode] = pl
        print(f"3class {mode:4s} 70/30 {r30['ba']:.4f} LOSO {rl['ba']:.4f}", flush=True)
    # 嵌套 LOSO（选 ref/car/lap）
    pred = np.empty(len(ys), dtype=int)
    chosen = []
    for i in range(len(ys)):
        outer = np.arange(len(ys)) != i
        idx = np.where(outer)[0]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        scores = {}
        for mode, X in parts.items():
            p = np.empty(len(idx), dtype=int)
            for itr, ite in sgk.split(X[idx], ys[idx], groups=idx):
                p[ite] = clf().fit(X[idx][itr], ys[idx][itr]).predict(X[idx][ite])
            scores[mode] = float(balanced_accuracy_score(ys[idx], p))
        best = max(scores.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        X = parts[best]
        pred[i] = int(clf().fit(X[outer], ys[outer]).predict(X[i:i + 1])[0])
    from collections import Counter
    out["three_class"]["nested"] = {"loso": metrics(ys, pred),
                                    "chosen": dict(Counter(chosen))}
    print("3class nested LOSO", round(out["three_class"]["nested"]["loso"]["ba"], 4),
          out["three_class"]["nested"]["chosen"], flush=True)

    # 2 类副线：A(1) vs C(0)，65 人
    sub = np.isin(ys, [0, 1])
    y2 = (ys[sub] == 1).astype(int)
    items2 = [it for it, keep in zip(items, sub) if keep]
    out["two_class"]["n"] = int(sub.sum())
    out["two_class"]["groups"] = {"C": int((y2 == 0).sum()), "A": int((y2 == 1).sum())}
    for mode, X in parts.items():
        X2 = X[sub]
        # LOSO
        pl = np.empty(len(y2), dtype=int)
        for i in range(len(y2)):
            m = np.arange(len(y2)) != i
            pl[i] = int(clf().fit(X2[m], y2[m]).predict(X2[i:i + 1])[0])
        # 70/30（按类分层，确定性：按 sid 排序取前 70%）
        tr2, te2 = [], []
        for g in sorted(set(y2)):
            gi = [i for i in range(len(items2)) if y2[i] == g]
            gi = sorted(gi, key=lambda i: items2[i]["sid"])
            k = max(1, int(round(len(gi) * 0.7)))
            tr2 += gi[:k]; te2 += gi[k:]
        tr2, te2 = np.array(tr2), np.array(te2)
        r30 = metrics(y2[te2], clf().fit(X2[tr2], y2[tr2]).predict(X2[te2]))
        out["two_class"][mode] = {"loso": metrics(y2, pl), "7030": r30,
                                  "n_train_loso": int(len(y2) - 1)}
        print(f"2class {mode:4s} 70/30 {r30['ba']:.4f} LOSO {out['two_class'][mode]['loso']['ba']:.4f}",
              flush=True)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
