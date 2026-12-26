#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_qual_dev.py — ADFTD 第十三轮：伪迹段剔除与稳健聚合（dev-only）。

动机：ADFTD raw 含眼动/肌电/吞咽伪迹（数据集 README 明说未去伪迹）；官方 derivatives 用 ASR+ICA
去伪迹后 zsubj 的 F 召回升到 .609，但口径不一致。本轮只动**段级质量控制**（同一 raw、同一特征）：
  - 剔除：段内任导 max|x| > thr（150 µV 主口径；100 µV 敏感性）；
  - 聚合：均值 / 10% 截尾均值 / 中位数（剔除后）；
  - 对照：不做剔除的均值（应复现 .6601）、只做截尾均值。
另报告每被试剔除比例（描述性；不当作特征——它与病情/配合度相关，避免伪迹混杂进模型）。
口径：1 s/256 Hz、5 带 log bandpower、zsubj⊕mean 或 zsubj、logreg、70/30 + LOSO。**test 不参与**。
用法：`.venv/bin/python tools/adftd_qual_dev.py --out runs/<rid>/adftd_qual.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, FS_TGT, split_7030  # noqa: E402
from adftd_rf import BANDS, CH, subjects  # noqa: E402

SEG = 256
THRS = {"150uV": 150e-6, "100uV": 100e-6}


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def load(path: Path) -> np.ndarray:
    import mne
    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    names = list(raw.ch_names)
    idx = [names.index(c) for c in CH if c in names]
    raw.pick([names[i] for i in idx])
    raw.resample(FS_TGT, verbose="ERROR")
    data = raw.get_data().astype(np.float64)
    raw.close()
    return data


def seg_bandpower(X: np.ndarray) -> np.ndarray:
    """X (n,ch,256) → (n,5,ch) log bandpower。"""
    f, psd = welch(X, fs=FS_TGT, nperseg=SEG, noverlap=0, axis=-1)
    out = np.empty((len(X), len(BANDS), X.shape[1]), dtype=np.float64)
    for b, (lo, hi) in enumerate(BANDS):
        out[:, b] = np.log10(psd[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-20)
    return out


def aggregate(A: np.ndarray, method: str) -> np.ndarray:
    """A (n,5,ch) → 被试级 (5,ch)（zsubj 后再聚合的口径在下面单独处理）。"""
    if method == "mean":
        return A.mean(axis=0)
    if method == "median":
        return np.median(A, axis=0)
    if method == "trim10":
        lo, hi = np.percentile(A, [10, 90], axis=0)
        mask = (A >= lo) & (A <= hi)
        return np.nanmean(np.where(mask, A, np.nan), axis=0)
    raise ValueError(method)


def zsubj_of(A: np.ndarray) -> np.ndarray:
    mu = A.mean(axis=(0, 2), keepdims=True)
    sd = A.std(axis=(0, 2), keepdims=True) + 1e-9
    return ((A - mu) / sd).mean(axis=0)


def zsubj_then(A: np.ndarray, agg: str) -> np.ndarray:
    mu = A.mean(axis=(0, 2), keepdims=True)
    sd = A.std(axis=(0, 2), keepdims=True) + 1e-9
    Z = (A - mu) / sd
    if agg == "mean":
        return Z.mean(axis=0)
    if agg == "median":
        return np.median(Z, axis=0)
    if agg == "trim10":
        lo, hi = np.percentile(Z, [10, 90], axis=0)
        m = (Z >= lo) & (Z <= hi)
        return np.nanmean(np.where(m, Z, np.nan), axis=0)
    raise ValueError(agg)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    items = subjects()
    y = np.array([it["group"] for it in items])
    data = []
    for k, it in enumerate(items, 1):
        data.append(load(it["path"]))
        if k % 10 == 0 or k == len(items):
            print(f"  load {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)

    segA, keep = {}, {}
    for k, d in enumerate(data):
        n = d.shape[1] // SEG
        X = d[:, :n * SEG].reshape(len(CH), n, SEG).transpose(1, 0, 2)
        segA[k] = seg_bandpower(X)
        # raw 含大慢漂移（|x| 可达数 mV），绝对幅值阈值会误杀；QC 用 1 Hz 高通后的幅值
        hp = sosfiltfilt(butter(4, 1.0, btype="highpass", fs=FS_TGT, output="sos"),
                         d.astype(np.float64), axis=1)
        Xhp = hp[:, :n * SEG].reshape(len(CH), n, SEG).transpose(1, 0, 2)
        amp = np.abs(Xhp).max(axis=(1, 2))                # 每段高通后最大幅值（V）
        keep[k] = {"amp": amp, "keep150": amp <= THRS["150uV"],
                   "keep100": amp <= THRS["100uV"]}
    rates = {t: float(np.mean([keep[k][f"keep{t.replace('uV', '')}"].mean()
                              for k in range(len(data))])) for t in THRS}
    print("reject rates", rates, flush=True)

    names = ["keep_none", "keep150", "keep100"]
    res = {}
    for keepname in names:
        for agg in ("mean", "median", "trim10"):
            rows = []
            for k in range(len(data)):
                A = segA[k]
                if keepname != "keep_none" and keep[k][keepname].sum() >= 30:
                    A = A[keep[k][keepname]]
                z = zsubj_then(A, "mean")
                m = aggregate(A, agg).reshape(-1)
                rows.append((z, m))
            for variant in ("zsubj", "zsubj+aggmean", "zsubj+aggagg"):
                if variant == "zsubj":
                    X = np.nan_to_num(np.stack([r[0].reshape(-1) for r in rows]), nan=0.0)
                elif variant == "zsubj+aggmean":
                    if agg != "mean":
                        continue
                    X = np.nan_to_num(np.stack([np.concatenate([r[0].reshape(-1), r[1]])
                                                for r in rows]), nan=0.0)
                else:
                    if agg == "mean":
                        continue
                    X = np.nan_to_num(np.stack([np.concatenate([r[0].reshape(-1), r[1]])
                                                for r in rows]), nan=0.0)
                tr, te = split_7030(items)
                tr, te = np.array(tr), np.array(te)
                p30 = clf().fit(X[tr], y[tr]).predict(X[te])
                pl = np.empty(len(y), dtype=int)
                for i in range(len(y)):
                    m = np.arange(len(y)) != i
                    pl[i] = int(clf().fit(X[m], y[m]).predict(X[i:i + 1])[0])
                res[f"{keepname}|{agg}|{variant}"] = {
                    "dim": int(X.shape[1]), "7030": metrics(y[te], p30),
                    "loso": metrics(y, pl)}
                print(f"{keepname:10s} {agg:6s} {variant:16s} "
                      f"70/30 {res[f'{keepname}|{agg}|{variant}']['7030']['ba']:.4f} "
                      f"LOSO {res[f'{keepname}|{agg}|{variant}']['loso']['ba']:.4f}", flush=True)

    out = {"schema": "adftd_qual_dev/v1",
           "scope": "ADFTD 3 类 dev-only：伪迹段剔除 + 稳健聚合；无 test 评分",
           "protocol": {"segment": "1 s / 256 Hz", "reject": "任导 max|x| > thr",
                        "thresholds_uv": {"150uV": 150, "100uV": 100},
                        "aggregation": "mean/median/trim10（zsubj 用剔除后段）",
                        "clf": "logreg(C=1, balanced)", "splits": "70/30 + LOSO(88)"},
           "reject_rate_subject_mean": rates,
           "results": res,
           "elapsed_s": round(time.time() - t0, 1)}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
