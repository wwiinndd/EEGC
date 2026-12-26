#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_ftrbank_dev.py — ADFTD 第八轮：扩展特征库 + EA 黎曼切空间（dev-only）。

背景（`notes/adftd-hier-2026-11-17.md`）：
  - ADFTD 3 类 A/C/F，88 人；dev 最好 = 1 s / 256 Hz / 被试内 z ⊕ raw mean / logreg，
    LOSO(88) **.6601 [.552,.755]**、70/30 .6681；嵌套 LOSO 复核通过（EXP-175）；
  - 已排除：双极（.5258）、空间滤波（CAR .6595 / Laplacian .5960）、层级分类（≤.4931）、
    熵（嵌套后无效）、+grad（置换 p=.074）；F（FTD）召回 .478 是主要短板。
  - 本轮按"换表示"推进，不动数据/划分/标签：
    1. **特征库**：频带比值（慢化指数）、谱斜率/截距、alpha 峰频/峰功率、Hjorth 活动度/复杂度、
       段级慢化指数的被试内分位（时间持续性）、5 区 × 4 带的区域相干；
    2. **EA 黎曼切空间**：每被试段协方差 → 被试均值白化（Euclidean alignment，无标签）→
       逐段 logm → 被试内均值/标准差；另给不做 EA 的 logm(Σ) 均值作对照；
    3. 所有候选在 **LOSO(88) + 70/30** 上评估；候选之间用**嵌套 LOSO**（外层留一被试、
       内层 StratifiedGroupKFold(5) 按被试）选，给无选择偏差估计；
    4. 对最好候选做被试配对 bootstrap（vs base），并输出逐类 recall/混淆矩阵。
  **test 不参与**；不使用任何标签以外的临床变量（Age/MMSE/Gender 一律未用）。

用法：`.venv/bin/python tools/adftd_ftrbank_dev.py --out runs/<rid>/adftd_ftrbank.json`
产出：`<out>` 同目录 `feats.npz`（被试级特征块缓存，供置换脚本复用）。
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
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, FS_TGT, split_7030, subject_feats  # noqa: E402
from adftd_rf import BANDS, CH, subjects  # noqa: E402

SEG = 256
REGIONS = {
    "frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"],
    "central": ["C3", "C4", "Cz"],
    "parietal": ["P3", "P4", "Pz"],
    "occipital": ["O1", "O2"],
    "temporal": ["T3", "T4", "T5", "T6"],
}
RPAIRS = [(i, j) for i in range(len(REGIONS)) for j in range(i + 1, len(REGIONS))]


def clf(C: float = 1.0):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=C))


# ---------------------------------------------------------------- feature blocks
def band_ratio(A: np.ndarray) -> np.ndarray:
    """(n,5,ch) log bandpower → 被试级 log 频带比值（6×ch）。

    比值在**每段线性功率**上算再取 log、再对被试取均值（比值对幅值不敏感）。
    """
    P = np.power(10.0, A.astype(np.float64))
    d, t, al, be, ga = (P[:, i] for i in range(5))
    r = np.stack([t / (al + 1e-20), d / (al + 1e-20), (d + t) / (al + be + 1e-20),
                  d / (t + 1e-20), t / (be + 1e-20), al / (be + 1e-20)], axis=1)  # (n,6,ch)
    return np.log10(r + 1e-20).mean(axis=0).reshape(-1)


def spectral(A: np.ndarray, psd_mean: np.ndarray, freqs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """谱斜率/截距（2–40 Hz 的 log-log 拟合）+ alpha 峰频/峰功率（7–13 Hz）。"""
    f = freqs
    m = (f >= 2) & (f <= 40)
    x = np.log10(f[m])
    y = np.log10(psd_mean[m] + 1e-20)               # (nf, ch)
    xc = x - x.mean()
    slope = (xc[:, None] * (y - y.mean(axis=0))).sum(axis=0) / (xc ** 2).sum()
    inter = y.mean(axis=0) - slope * x.mean()
    am = (f >= 7) & (f <= 13)
    idx = np.argmax(psd_mean[am], axis=0)
    peak_f = f[am][idx]
    peak_p = np.log10(psd_mean[am][idx, np.arange(psd_mean.shape[1])] + 1e-20)
    return (np.concatenate([slope, inter]),
            np.concatenate([peak_f, peak_p]))


def hjorth(X: np.ndarray) -> np.ndarray:
    """Hjorth mobility / complexity（逐段逐导 → 被试均值）。X (n,ch,t)。"""
    x = X.astype(np.float64)
    d1 = np.diff(x, axis=2)
    d2 = np.diff(x, n=2, axis=2)
    v0 = x.var(axis=2) + 1e-20
    v1 = d1.var(axis=2) + 1e-20
    v2 = d2.var(axis=2) + 1e-20
    mob = np.sqrt(v1 / v0)
    comp = np.sqrt(v2 / v1) / (mob + 1e-20)
    return np.concatenate([np.clip(mob, 0, 50).mean(axis=0),
                           np.clip(comp, 0, 50).mean(axis=0)])


def slow_quantiles(A: np.ndarray) -> np.ndarray:
    """逐段慢化指数 SI=(delta+theta)/(alpha+beta) → 被试内 q10/q50/q90（3×ch）。"""
    P = np.power(10.0, A.astype(np.float64))
    d, t, al, be = (P[:, i] for i in range(4))
    si = (d + t) / (al + be + 1e-20)
    q = np.percentile(np.log10(si + 1e-20), [10, 50, 90], axis=0)   # (3,ch)
    return q.reshape(-1)


def region_coh(data: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """5 区平均信号 → 区域对 × 4 带相干（逐段幅度相干，再跨段/带平均）。

    data (ch, T)；区域 = 区内导联算术平均；逐段去均值后 rfft。
    """
    idx = {c: i for i, c in enumerate(CH)}
    n = data.shape[1] // SEG
    Y = np.stack([data[:, : n * SEG][[idx[c] for c in cols]].mean(axis=0)
                  for cols in REGIONS.values()])                      # (5, n*SEG)
    Y = Y.reshape(len(REGIONS), n, SEG).transpose(1, 0, 2)            # (n,5,SEG)
    Y = Y - Y.mean(axis=2, keepdims=True)
    F = np.fft.rfft(Y, axis=2)                                        # (n,5,129)
    bands4 = BANDS[:4]
    out = []
    for i, j in RPAIRS:
        Sxy = (F[:, i] * np.conj(F[:, j])).mean(axis=0)
        Sxx = (F[:, i] * np.conj(F[:, i])).mean(axis=0).real
        Syy = (F[:, j] * np.conj(F[:, j])).mean(axis=0).real
        coh = np.abs(Sxy) / np.sqrt(np.abs(Sxx * Syy) + 1e-30)        # (129,)
        out.append([coh[(freqs >= lo) & (freqs < hi)].mean() for lo, hi in bands4])
    return np.asarray(out, dtype=np.float64).reshape(-1)              # 10 pairs × 4 bands


def riemann(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """段协方差 + EA 白化 + 逐段 logm → 被试内 mean/std；另给无 EA 的 logm(Σ) 均值。

    返回 (tan_ea_mean 190, tan_ea_std 190, tan_glob_mean 190)。
    """
    x = X.astype(np.float64)
    x = x - x.mean(axis=2, keepdims=True)
    C = x @ x.transpose(0, 2, 1) / (SEG - 1)                          # (n,19,19)
    I = np.eye(C.shape[1])
    tr = np.trace(C, axis1=1, axis2=2) / C.shape[1]
    C = C + (1e-6 * tr)[:, None, None] * I
    Cbar = C.mean(axis=0)
    w, v = np.linalg.eigh(Cbar)
    W = (v * np.clip(w, 1e-12, None) ** -0.5) @ v.T                   # 对称白化
    Ca = W @ C @ W
    w2, v2 = np.linalg.eigh(Ca)
    L = (v2 * np.log(np.clip(w2, 1e-12, None))[..., None, :]) @ v2.transpose(0, 2, 1)
    iu = np.triu_indices(C.shape[1])
    T = L[:, iu[0], iu[1]]                                            # (n,190)
    # 无 EA 对照：logm(C) 的均值
    wg, vg = np.linalg.eigh(C)
    Lg = (vg * np.log(np.clip(wg, 1e-12, None))[..., None, :]) @ vg.transpose(0, 2, 1)
    G = Lg[:, iu[0], iu[1]]
    return T.mean(axis=0), T.std(axis=0), G.mean(axis=0)


def subject_blocks(path: Path) -> dict[str, np.ndarray]:
    import mne
    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    names = list(raw.ch_names)
    idx = [names.index(c) for c in CH if c in names]
    if len(idx) != len(CH):
        raise SystemExit(f"{path.name}: 缺导 {sorted(set(CH) - set(names))}")
    raw.pick([names[i] for i in idx])
    raw.resample(FS_TGT, verbose="ERROR")
    data = raw.get_data().astype(np.float64)
    raw.close()

    n = data.shape[1] // SEG
    X = data[:, : n * SEG].reshape(len(CH), n, SEG).transpose(1, 0, 2)   # (n,ch,256)
    f, psd = welch(X, fs=FS_TGT, nperseg=SEG, noverlap=0, axis=-1)        # (n,ch,129)
    A = np.empty((n, len(BANDS), len(CH)), dtype=np.float32)
    for b, (lo, hi) in enumerate(BANDS):
        A[:, b] = np.log10(psd[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-20)

    psd_mean = psd.mean(axis=0).T                                        # (129,ch)
    slope, alpha = spectral(A, psd_mean, f)
    blocks = {
        "zsubj": ((A - A.mean(axis=(0, 2), keepdims=True))
                  / (A.std(axis=(0, 2), keepdims=True) + 1e-9)).mean(axis=0).reshape(-1),
        "mean": A.mean(axis=0).reshape(-1),
        "ratio": band_ratio(A),
        "slope": slope,
        "alpha": alpha,
        "hjorth": hjorth(X),
        "slowq": slow_quantiles(A),
        "coh": region_coh(data, f),
    }
    ea_m, ea_s, gl_m = riemann(X)
    blocks["tan_ea"], blocks["tan_ea_std"], blocks["tan_glob"] = ea_m, ea_s, gl_m
    return {k: v.astype(np.float32) for k, v in blocks.items()}


# ---------------------------------------------------------------- evaluation
def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)},
            "confusion_matrix_rows_true_cols_pred": cm.tolist()}


def loso_pred(X: np.ndarray, y: np.ndarray, C: float = 1.0) -> np.ndarray:
    pr = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pr[i] = int(clf(C).fit(X[m], y[m]).predict(X[i:i + 1])[0])
    return pr


def paired_ci(y, pa, pb, n_boot=2000, seed=0):
    """配对 bootstrap：BA(pa) − BA(pb) 的 95% CI（重抽被试）。"""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        j = rng.integers(0, len(y), len(y))
        if len(np.unique(y[j])) < 2:
            continue
        d.append(balanced_accuracy_score(y[j], pa[j]) - balanced_accuracy_score(y[j], pb[j]))
    return {"delta": float(balanced_accuracy_score(y, pa) - balanced_accuracy_score(y, pb)),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "n_boot": len(d)}


CANDIDATES = [
    ("base", ("zsubj", "mean")),
    ("base+ratio", ("zsubj", "mean", "ratio")),
    ("base+slope", ("zsubj", "mean", "slope")),
    ("base+alpha", ("zsubj", "mean", "alpha")),
    ("base+hjorth", ("zsubj", "mean", "hjorth")),
    ("base+slowq", ("zsubj", "mean", "slowq")),
    ("base+coh", ("zsubj", "mean", "coh")),
    ("base+ratio+slowq", ("zsubj", "mean", "ratio", "slowq")),
    ("base+coh+slowq", ("zsubj", "mean", "coh", "slowq")),
    ("base+tan_ea", ("zsubj", "mean", "tan_ea")),
    ("base+tan_ea_std", ("zsubj", "mean", "tan_ea_std")),
    ("base+all", ("zsubj", "mean", "ratio", "slope", "alpha", "hjorth", "slowq", "coh")),
    ("tan_ea", ("tan_ea",)),
    ("tan_glob", ("tan_glob",)),
]


def Z(parts: dict, keys) -> np.ndarray:
    return np.concatenate([parts[k] for k in keys], axis=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--nested", action="store_true", help="额外跑嵌套 LOSO（约 +3–5 min）")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    t0 = time.time()
    items = subjects()
    if args.limit:
        items = items[: args.limit]
    ys = np.array([it["group"] for it in items])
    print(f"subjects {len(items)} groups { {CLASSES[g]: int((ys == g).sum()) for g in sorted(set(ys))} }",
          flush=True)

    per = []
    for k, it in enumerate(items, 1):
        per.append(subject_blocks(it["path"]))
        if k % 10 == 0 or k == len(items):
            print(f"  {k}/{len(items)} blocks, {time.time() - t0:.0f}s", flush=True)
    parts = {k: np.stack([p[k] for p in per]) for k in per[0]}
    print("parts " + ", ".join(f"{k}{v.shape}" for k, v in parts.items()), flush=True)

    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    out = {
        "schema": "adftd_ftrbank_dev/v1",
        "scope": "ADFTD 3 类 A/C/F（88 人）dev-only；LOSO(88) + 70/30 + 嵌套；无 test 评分",
        "protocol": {
            "segment": "1 s / 256 Hz（非重叠，599 段/人）",
            "features": {
                "zsubj": "5 带 log bandpower 的被试内 z 后按段平均（95）",
                "mean": "5 带 log bandpower 按段平均（95）",
                "ratio": "6 个频带比值的逐段 log10 后被试均值（114）",
                "slope": "2–40 Hz log-log 谱斜率 + 截距（38）",
                "alpha": "7–13 Hz alpha 峰频 + 峰功率（38）",
                "hjorth": "Hjorth mobility + complexity 被试均值（38）",
                "slowq": "逐段慢化指数 (δ+θ)/(α+β) 的被试内 q10/q50/q90（57）",
                "coh": "5 区 10 对 × 4 带区域幅度相干（40）",
                "tan_ea": "EA（被试均值协方差白化，无标签）后逐段 logm 的被试均值（190）",
                "tan_ea_std": "同上逐段 logm 的被试内标准差（190）",
                "tan_glob": "无 EA 的 logm(Σ) 被试均值（190）",
            },
            "transductive": ["zsubj", "tan_ea", "tan_ea_std", "tan_glob"],
            "clf": "StandardScaler + LogisticRegression(class_weight=balanced, C=1)",
            "splits": "70/30（adftd_rf 同一切分）+ LOSO(88)",
            "nested": "外层 LOSO；内层 StratifiedGroupKFold(5, shuffle, seed=0) 按被试选候选",
        },
        "data": {"subjects": len(items),
                 "group_counts": {CLASSES[g]: int((ys == g).sum()) for g in sorted(set(ys))},
                 "channels": len(CH), "bands": BANDS},
        "results": {}, "nested": {}, "paid": {},
    }

    loso_preds = {}
    for name, keys in CANDIDATES:
        X = Z(parts, keys)
        pred30 = clf().fit(X[tr], ys[tr]).predict(X[te])
        pl = loso_pred(X, ys)
        r30 = metrics(ys[te], pred30)
        rl = metrics(ys, pl)
        out["results"][name] = {"dim": int(X.shape[1]), "n_transductive_blocks":
                                sum(1 for k in keys if k in ("zsubj", "tan_ea", "tan_ea_std", "tan_glob")),
                                "7030": r30, "loso": rl}
        loso_preds[name] = pl
        print(f"{name:20s} dim {X.shape[1]:4d} 70/30 {r30['ba']:.4f} LOSO {rl['ba']:.4f} "
              f"F-recall {rl['per_class_recall']['F']:.3f}", flush=True)

    base = loso_preds["base"]
    out["paid"]["vs_base_loso"] = {
        name: paired_ci(ys, pl, base) for name, pl in loso_preds.items() if name != "base"}

    if args.nested:
        cand = CANDIDATES
        pred_nested = np.empty(len(ys), dtype=int)
        chosen = []
        for i in range(len(ys)):
            outer = np.arange(len(ys)) != i
            idx = np.where(outer)[0]
            yin = ys[idx]
            sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
            scores = {}
            for name, keys in cand:
                X = Z(parts, keys)
                p = np.empty(len(idx), dtype=int)
                for itr, ite in sgk.split(X[idx], yin, groups=idx):
                    p[ite] = clf().fit(X[idx][itr], yin[itr]).predict(X[idx][ite])
                scores[name] = float(balanced_accuracy_score(yin, p))
            best = max(scores.items(), key=lambda kv: kv[1])[0]
            chosen.append(best)
            keys = dict(cand)[best]
            X = Z(parts, keys)
            pred_nested[i] = int(clf().fit(X[outer], ys[outer]).predict(X[i:i + 1])[0])
        from collections import Counter
        out["nested"] = {"loso": metrics(ys, pred_nested),
                         "chosen_counts": dict(Counter(chosen))}
        best_fixed = max(out["results"].items(), key=lambda kv: kv[1]["loso"]["ba"])
        out["nested"]["delta_vs_fixed_best"] = float(
            out["nested"]["loso"]["ba"] - best_fixed[1]["loso"]["ba"])
        out["nested"]["paired_vs_base"] = paired_ci(ys, pred_nested, base)
        print("nested LOSO", round(out["nested"]["loso"]["ba"], 4),
              "chosen", out["nested"]["chosen_counts"], flush=True)

    out["best_fixed"] = max(out["results"].items(), key=lambda kv: kv[1]["loso"]["ba"])[0]
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    np.savez_compressed(p.parent / "feats.npz", **parts, y=ys,
                        sid=np.array([it["sid"] for it in items]))
    print("best fixed", out["best_fixed"], round(out["results"][out["best_fixed"]]["loso"]["ba"], 4),
          f"({out['elapsed_s']}s)", flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
