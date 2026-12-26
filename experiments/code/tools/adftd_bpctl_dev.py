#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_bpctl_dev.py — ADFTD 控制实验：raw + 0.5–45 Hz 带通（dev-only）。

问题：官方 derivatives 把 deriv zsubj 的 LOSO 推到 .6828（raw zsubj .6546），
但 derivatives = 带通 + A1-A2 重参考 + ASR + ICA 去伪迹。增益到底来自哪一步？
本控制只做**带通 0.5–45 Hz**（与 derivatives 相同的通带），其余管线逐字不变：
  1 s / 256 Hz / 5 带 log bandpower / zsubj（以及 zsubj⊕mean）/ logreg / LOSO + 70/30。
若 raw_bp zsubj ≈ .68 → 增益主要来自滤波（慢漂/线噪）；若 ≈ .65 → 来自 ASR/ICA 去伪迹。
另给 50 Hz 陷波对照。**test 不参与**。
用法：`.venv/bin/python tools/adftd_bpctl_dev.py --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt, welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, FS_TGT, split_7030  # noqa: E402
from adftd_rf import BANDS, CH, subjects  # noqa: E402

SEG = 256


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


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


def feats_of(data: np.ndarray) -> dict[str, np.ndarray]:
    n = data.shape[1] // SEG
    X = data[:, : n * SEG].reshape(len(CH), n, SEG).transpose(1, 0, 2)
    f, psd = welch(X, fs=FS_TGT, nperseg=SEG, noverlap=0, axis=-1)
    A = np.empty((n, len(BANDS), len(CH)), dtype=np.float32)
    for b, (lo, hi) in enumerate(BANDS):
        A[:, b] = np.log10(psd[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-20)
    z = ((A - A.mean(axis=(0, 2), keepdims=True))
         / (A.std(axis=(0, 2), keepdims=True) + 1e-9)).mean(axis=0).reshape(-1)
    mean = A.mean(axis=0).reshape(-1)
    return {"zsubj": z, "mean": mean, "base": np.concatenate([z, mean])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    items = subjects()
    ys = np.array([it["group"] for it in items])
    sos = butter(4, [0.5, 45.0], btype="bandpass", fs=500.0, output="sos")
    b, a = iirnotch(50.0, 30.0, fs=500.0)
    per = {"bp": [], "bp_notch": []}
    for k, it in enumerate(items, 1):
        import mne
        raw = mne.io.read_raw_eeglab(str(it["path"]), preload=True, verbose="ERROR")
        names = list(raw.ch_names)
        idx = [names.index(c) for c in CH if c in names]
        raw.pick([names[i] for i in idx])
        data = raw.get_data().astype(np.float64)
        raw.close()
        d_bp = sosfiltfilt(sos, data, axis=1)
        per["bp"].append(feats_of(d_bp))
        per["bp_notch"].append(feats_of(filtfilt(b, a, d_bp, axis=1)))
        if k % 20 == 0 or k == len(items):
            print(f"  {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    out = {"schema": "adftd_bpctl_dev/v1",
           "scope": "ADFTD 3 类（88 人）dev-only：raw + 0.5–45 Hz 带通控制；无 test 评分",
           "protocol": {"filter": "Butterworth 4th, 0.5–45 Hz, zero-phase sosfiltfilt @500 Hz",
                        "notch": "50 Hz IIR notch Q=30（对照）",
                        "feature": "1 s / 256 Hz, 5 带 log bandpower, 被试内 z（及 ⊕mean）",
                        "clf": "logreg(C=1, balanced)", "splits": "70/30 + LOSO(88)",
                        "transductive": ["zsubj"]},
           "results": {}}
    for cond, rows in per.items():
        for key in ("zsubj", "base"):
            X = np.stack([r[key] for r in rows])
            pred30 = clf().fit(X[tr], ys[tr]).predict(X[te])
            pl = loso_pred(X, ys)
            out["results"][f"{cond}_{key}"] = {"dim": int(X.shape[1]),
                                               "7030": metrics(ys[te], pred30),
                                               "loso": metrics(ys, pl)}
            print(f"{cond}_{key:6s} 70/30 {out['results'][f'{cond}_{key}']['7030']['ba']:.4f} "
                  f"LOSO {out['results'][f'{cond}_{key}']['loso']['ba']:.4f}", flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
