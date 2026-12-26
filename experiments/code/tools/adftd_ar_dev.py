#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_ar_dev.py — ADFTD 第十六轮：AR 模型系数 + 谱边缘频率（dev-only）。

动机（经典 EEG 特征，文献常用但本项目未试）：
  - **AR(p) 系数**：对每导 4 s epoch 拟合 AR(10)，系数刻画谱形状（比 5 带更细），对“慢化”敏感；
  - **谱边缘频率 SEF95 / 中位频率**：AD 的慢化会让 SEF95/median 下降，是比频带功率更直接的指标。
口径：base 来自缓存 `feats.npz`（1 s/256 Hz zsubj⊕mean）；AR/SEF 从同一 raw 重采样信号计算；
  被试级 = epoch 平均；70/30 + LOSO(88) + 嵌套选型。**test 不参与**。
用法：`.venv/bin/python tools/adftd_ar_dev.py --raw-feats <feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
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
from adftd_rf import CH, subjects  # noqa: E402

EPOCH = 4  # s
P = 10


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=1.0))


def ar_features(data: np.ndarray) -> np.ndarray:
    """data (ch,T) → AR(10) 系数（每导均值）+ 残差方差（每导）。"""
    T = EPOCH * int(FS_TGT)
    n = data.shape[1] // T
    X = data[:, :n * T].reshape(len(CH), n, T).transpose(1, 0, 2)  # (n,ch,T)
    X = X - X.mean(axis=2, keepdims=True)
    # 自相关（每 epoch、每导，lag 0..P）
    f = np.fft.rfft(X, n=2 * T, axis=2)
    ac = np.fft.irfft(np.abs(f) ** 2, n=2 * T, axis=2)[..., :P + 1] / T   # (n,ch,P+1)
    ac = ac.transpose(1, 0, 2)                                            # (ch,n,P+1)
    R = ac[..., :P]                                                       # (ch,n,P)
    # Toeplitz 矩阵 (ch,n,P,P)
    idx = np.arange(P)
    lag = np.abs(idx[:, None] - idx[None, :])
    Toep = R[..., lag]                                                    # (ch,n,P,P)
    rhs = ac[..., 1:P + 1]                                                # (ch,n,P)
    coef = np.linalg.solve(Toep + 1e-8 * np.eye(P), rhs[..., None])[..., 0]  # (ch,n,P)
    resid = ac[..., 0] - (coef * rhs).sum(axis=-1)                        # (ch,n)
    coef_m = coef.mean(axis=1).reshape(-1)                                # ch*P
    resid_m = np.log10(np.clip(resid.mean(axis=1), 1e-20, None))
    return np.concatenate([coef_m, resid_m])


def sef_features(data: np.ndarray) -> np.ndarray:
    """SEF95 与中位频率（每导，来自整段平均 PSD）。"""
    f, psd = welch(data, fs=FS_TGT, nperseg=1024, noverlap=512, axis=-1)
    m = (f >= 1) & (f <= 45)
    f, psd = f[m], psd[:, m]
    c = np.cumsum(psd, axis=1) / psd.sum(axis=1, keepdims=True)
    sef95 = np.array([f[np.searchsorted(c[ch], 0.95)] for ch in range(len(CH))])
    med = np.array([f[np.searchsorted(c[ch], 0.50)] for ch in range(len(CH))])
    return np.concatenate([sef95, med])


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def loso_pred(X, y):
    pr = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pr[i] = int(clf().fit(X[m], y[m]).predict(X[i:i + 1])[0])
    return pr


def paired_ci(y, pa, pb, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        j = rng.integers(0, len(y), len(y))
        if len(np.unique(y[j])) < 2:
            continue
        d.append(balanced_accuracy_score(y[j], pa[j]) - balanced_accuracy_score(y[j], pb[j]))
    return {"delta": float(balanced_accuracy_score(y, pa) - balanced_accuracy_score(y, pb)),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-feats", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-nested", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    items = subjects()
    y = np.array([it["group"] for it in items])
    F = np.load(args.raw_feats)
    base = np.concatenate([F["zsubj"], F["mean"]], axis=1)
    ar, sef = [], []
    for k, it in enumerate(items, 1):
        import mne
        raw = mne.io.read_raw_eeglab(str(it["path"]), preload=True, verbose="ERROR")
        names = list(raw.ch_names)
        idx = [names.index(c) for c in CH if c in names]
        raw.pick([names[i] for i in idx])
        raw.resample(FS_TGT, verbose="ERROR")
        d = raw.get_data().astype(np.float64)
        raw.close()
        ar.append(ar_features(d))
        sef.append(sef_features(d))
        if k % 10 == 0 or k == len(items):
            print(f"  {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    AR = np.stack(ar)
    SEF = np.stack(sef)
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    sets = {
        "base": base,
        "base+ar": np.concatenate([base, AR], axis=1),
        "base+sef": np.concatenate([base, SEF], axis=1),
        "base+ar+sef": np.concatenate([base, AR, SEF], axis=1),
        "ar": AR,
        "ar+sef": np.concatenate([AR, SEF], axis=1),
    }
    out = {"schema": "adftd_ar_dev/v1",
           "scope": "ADFTD 3 类 dev-only：AR(10) 系数 + SEF95/中位频率；无 test 评分",
           "protocol": {"epoch_ar": "4 s（149/人）", "ar_order": P,
                        "clf": "logreg(C=1, balanced)", "splits": "70/30 + LOSO(88)",
                        "nested": "外层 LOSO；内层 SGKF(5, seed=0)"},
           "results": {}, "paid": {}}
    preds = {}
    for name, X in sets.items():
        p30 = clf().fit(X[tr], y[tr]).predict(X[te])
        pl = loso_pred(X, y)
        preds[name] = pl
        out["results"][name] = {"dim": int(X.shape[1]), "7030": metrics(y[te], p30),
                                "loso": metrics(y, pl)}
        print(f"{name:14s} dim {X.shape[1]:3d} 70/30 {out['results'][name]['7030']['ba']:.4f} "
              f"LOSO {out['results'][name]['loso']['ba']:.4f}", flush=True)
    out["paid"]["vs_base"] = {n: paired_ci(y, p, preds["base"])
                              for n, p in preds.items() if n != "base"}
    if args.skip_nested:
        out["elapsed_s"] = round(time.time() - t0, 1)
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        np.savez_compressed(p.parent / "ar_feats.npz", base=base, ar=AR, sef=SEF, y=y)
        print("wrote", p, "(skip-nested)", flush=True)
        return 0

    cand = list(sets)
    pred_n = np.empty(len(y), dtype=int)
    chosen = []
    for i in range(len(y)):
        outer = np.arange(len(y)) != i
        idx = np.where(outer)[0]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        sc = {}
        for name in cand:
            X = sets[name]
            p = np.empty(len(idx), dtype=int)
            for itr, ite in sgk.split(X[idx], y[idx], groups=idx):
                p[ite] = clf().fit(X[idx][itr], y[idx][itr]).predict(X[idx][ite])
            sc[name] = float(balanced_accuracy_score(y[idx], p))
        best = max(sc.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        pred_n[i] = int(clf().fit(sets[best][outer], y[outer]).predict(sets[best][i:i + 1])[0])
    from collections import Counter
    out["nested"] = {"loso": metrics(y, pred_n), "chosen_counts": dict(Counter(chosen)),
                     "paired_vs_base": paired_ci(y, pred_n, preds["base"])}
    print("nested LOSO", round(out["nested"]["loso"]["ba"], 4), dict(Counter(chosen)), flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    np.savez_compressed(p.parent / "ar_feats.npz", base=base, ar=AR, sef=SEF, y=y)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
