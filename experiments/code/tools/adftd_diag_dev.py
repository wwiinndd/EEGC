#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_diag_dev.py — ADFTD 3 类“问题出在哪”诊断（dev-only，无 test）。

问题：ADFTD 3 类在被试级无泄漏口径下稳定在 .66–.70（A/C/F 88 人），所有手工特征族都加不上去。
本脚本用已有缓存 + 一次重提特征，量化四类可能原因：
  1. **任务结构**：A vs F 是否是瓶颈（成对 LOSO BA + CI）；
  2. **样本量**：训练被试数 20%→100% 的学习曲线（是否还在上升）；
  3. **信号/测量噪声**：同被试奇偶段特征的 split-half 可靠性、split-half 预测一致性；
  4. **被试内数据量**：每被试只用前 k 段（50/100/200/400/全）时的 LOSO BA（更多段是否有用）；
  5. **效应量**：base 特征的 η²（类间/总方差）与置换零分布；
  6. **难例**：6 个模型的逐被试错误率，找出“谁都判错”的被试（标签/异质性嫌疑）。
**test 不参与**。用法：`.venv/bin/python tools/adftd_diag_dev.py --raw <feats.npz> --deriv <deriv.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, FS_TGT, split_7030  # noqa: E402
from adftd_rf import BANDS, CH, subjects  # noqa: E402

SEG = 256


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=1.0))


def loso_ba(X, y):
    pred = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pred[i] = int(clf().fit(X[m], y[m]).predict(X[i:i + 1])[0])
    return pred


def boot_ci(y, pred, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    b = []
    for _ in range(n_boot):
        j = rng.integers(0, len(y), len(y))
        if len(np.unique(y[j])) < 2:
            continue
        b.append(balanced_accuracy_score(y[j], pred[j]))
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def base_of(d):
    return np.concatenate([d["zsubj"], d["mean"]], axis=1)


def seg_feats(path: Path) -> np.ndarray:
    """一个被试的 1 s 段 bandpower (n,5,19)（与 adftd_1s_dev 同口径）。"""
    import mne
    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    names = list(raw.ch_names)
    idx = [names.index(c) for c in CH if c in names]
    raw.pick([names[i] for i in idx])
    raw.resample(FS_TGT, verbose="ERROR")
    data = raw.get_data().astype(np.float64)
    raw.close()
    n = data.shape[1] // SEG
    X = data[:, : n * SEG].reshape(len(CH), n, SEG).transpose(1, 0, 2)
    f, psd = welch(X, fs=FS_TGT, nperseg=SEG, noverlap=0, axis=-1)
    A = np.empty((n, len(BANDS), len(CH)), dtype=np.float64)
    for b, (lo, hi) in enumerate(BANDS):
        A[:, b] = np.log10(psd[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-20)
    return A


def zsubj_of(A):
    mu = A.mean(axis=(0, 2), keepdims=True)
    sd = A.std(axis=(0, 2), keepdims=True) + 1e-9
    return ((A - mu) / sd).mean(axis=0).reshape(-1)


def base_from_A(A):
    return np.concatenate([zsubj_of(A), A.mean(axis=0).reshape(-1)])


def metrics(y, pred, n_classes):
    cm = confusion_matrix(y, pred, labels=list(range(n_classes))).tolist()
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "ba_ci95": boot_ci(y, pred), "confusion": cm}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--deriv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    R = np.load(args.raw)
    D = np.load(args.deriv)
    y = R["y"]
    base = base_of(R)
    out = {"schema": "adftd_diag_dev/v1",
           "scope": "ADFTD 3 类（88 人）dev-only 诊断；无 test 评分",
           "protocol": {"features": "base = zsubj⊕mean（1 s/256 Hz）",
                        "clf": "logreg(C=1, balanced)", "cv": "LOSO"},
           "pairwise": {}, "learning_curve": {}, "effect_size": {},
           "split_half": {}, "segment_curve": {}, "hard_subjects": {}}

    # 1) 成对可分性
    for name, (a, b) in {"C_vs_A": (0, 1), "C_vs_F": (0, 2), "A_vs_F": (1, 2)}.items():
        m = (y == a) | (y == b)
        Xs, ys = base[m], y[m]
        pred = loso_ba(Xs, ys)
        out["pairwise"][name] = metrics(ys, pred, 2)
        print(name, "n", int(m.sum()), "BA", round(out["pairwise"][name]["ba"], 4),
              out["pairwise"][name]["ba_ci95"], flush=True)

    # 2) 学习曲线（被试数）
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
    # 固定一个 70/30 评估集，训练集再按比例抽样；重复多次随机切分
    rows = {}
    for frac in (0.2, 0.35, 0.5, 0.7, 0.85, 1.0):
        bas, ns = [], []
        for seed in range(10):
            s = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
            tr, te = next(s.split(base, y))
            rng = np.random.default_rng(seed)
            per = []
            for c in range(3):
                idx = tr[y[tr] == c]
                k = max(3, int(round(len(idx) * frac)))
                per += list(rng.choice(idx, k, replace=False))
            tr2 = np.array(per)
            mdl = clf().fit(base[tr2], y[tr2])
            bas.append(balanced_accuracy_score(y[te], mdl.predict(base[te])))
            ns.append(len(tr2))
        rows[str(frac)] = {"mean": float(np.mean(bas)), "sd": float(np.std(bas, ddof=1)),
                           "n_train_mean": float(np.mean(ns))}
        print(f"train frac {frac:.2f} BA {rows[str(frac)]['mean']:.4f} ± {rows[str(frac)]['sd']:.4f}",
              flush=True)
    out["learning_curve"] = rows

    # 3) 效应量 η²（逐特征）+ 置换零分布
    def eta2(X, yy):
        vals = []
        for j in range(X.shape[1]):
            x = X[:, j]
            grand = x.mean()
            ssb = sum(len(x[yy == c]) * (x[yy == c].mean() - grand) ** 2
                      for c in np.unique(yy))
            sst = ((x - grand) ** 2).sum() + 1e-20
            vals.append(ssb / sst)
        return np.asarray(vals)
    e_obs = eta2(base, y)
    rng = np.random.default_rng(0)
    null_max = []
    for _ in range(200):
        yy = rng.permutation(y)
        null_max.append(float(eta2(base, yy).max()))
    out["effect_size"] = {
        "max_eta2": float(e_obs.max()),
        "mean_top20_eta2": float(np.sort(e_obs)[-20:].mean()),
        "null_max_eta2_p95": float(np.percentile(null_max, 95)),
        "null_max_eta2_mean": float(np.mean(null_max)),
        "top10_feature_idx": [int(i) for i in np.argsort(e_obs)[-10:][::-1]]}
    print("eta2 max", round(e_obs.max(), 4), "null max p95",
          round(float(np.percentile(null_max, 95)), 4), flush=True)

    # 4) 难例：6 个模型的逐被试错误率
    sets = {"base": base,
            "base+ratio": np.concatenate([base, R["ratio"]], axis=1),
            "base+hjorth": np.concatenate([base, R["hjorth"]], axis=1),
            "base+slowq": np.concatenate([base, R["slowq"]], axis=1),
            "base+coh": np.concatenate([base, R["coh"]], axis=1),
            "deriv_zsubj": D["zsubj"]}
    err = np.zeros(len(y))
    preds = {}
    for name, X in sets.items():
        pr = loso_ba(X, y)
        preds[name] = pr
        err += (pr != y)
    order = np.argsort(-err)
    hard = [{"sid": R["sid"][i], "true": CLASSES[int(y[i])], "errors": int(err[i]),
             "preds": {n: CLASSES[int(preds[n][i])] for n in preds}}
            for i in order[:12]]
    out["hard_subjects"] = hard
    print("hard subjects:", [(h["sid"], h["true"], h["errors"]) for h in hard[:8]], flush=True)

    # 5) split-half 可靠性 + 段数曲线（重提特征）
    A_list = []
    for k, it in enumerate(subjects(), 1):
        A_list.append(seg_feats(it["path"]))
        if k % 20 == 0 or k == len(subjects()):
            print(f"  seg feats {k}/{len(subjects())} ({time.time() - t0:.0f}s)", flush=True)
    # split-half
    odd = np.stack([base_from_A(A[::2]) for A in A_list])
    even = np.stack([base_from_A(A[1::2]) for A in A_list])
    rs = []
    for j in range(odd.shape[1]):
        r = np.corrcoef(odd[:, j], even[:, j])[0, 1]
        if np.isfinite(r):
            rs.append(r)
    pred_odd = loso_ba(odd, y)
    pred_even = loso_ba(even, y)
    out["split_half"] = {
        "feature_reliability_mean_r": float(np.mean(rs)),
        "feature_reliability_median_r": float(np.median(rs)),
        "feature_reliability_p10_r": float(np.percentile(rs, 10)),
        "ba_odd": float(balanced_accuracy_score(y, pred_odd)),
        "ba_even": float(balanced_accuracy_score(y, pred_even)),
        "pred_agreement": float((pred_odd == pred_even).mean())}
    print("split-half r", round(out["split_half"]["feature_reliability_mean_r"], 3),
          "BA odd/even", round(out["split_half"]["ba_odd"], 4),
          round(out["split_half"]["ba_even"], 4), flush=True)

    # 段数曲线
    curve = {}
    for k in (50, 100, 200, 400, None):
        X = np.stack([base_from_A(A if k is None else A[:k]) for A in A_list])
        pred = loso_ba(X, y)
        curve[str(k)] = float(balanced_accuracy_score(y, pred))
        print(f"segments {k} BA {curve[str(k)]:.4f}", flush=True)
    out["segment_curve"] = curve
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
