#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_csp_dev.py — ADFTD 第十八轮：被试级协方差上的监督空间滤波（FBCSP-lite，dev-only）。

动机：本项目所有空间处理都是**无监督**的（原参考/CAR/Laplacian/区域/双极/EA），从未试过
**用训练标签学空间滤波器**的 CSP/FBCSP——这是 EEG 分类的经典方法（事件相关成分的方差差异）。
为在小样本上可控，做“被试级协方差上的 FBCSP-lite”：
  1. 每被试、每频带（δ/θ/α/β）在 2 s epoch 上求均值协方差 C_sub（19×19，加 ridge）；
  2. 每个外层折：用训练被试的类均值协方差求广义特征向量（C_c vs C_rest），每类取 4 个滤波器；
  3. 特征 = log(wᵀ C_sub w)（4 带 × 3 类 × 4 滤波 = 48 维），logreg；
  4. 外层 LOSO(88)；对照 = 同一 48 维空间里的“随机/恒等滤波器”不成立，故只与 base 比较；
     另给 base⊕csp。
**test 不参与**（CSP 只在训练折上用标签拟合）。
用法：`.venv/bin/python tools/adftd_csp_dev.py --raw-feats <feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, FS_TGT, split_7030  # noqa: E402
from adftd_rf import BANDS, CH, subjects  # noqa: E402

EPOCH = 2 * int(FS_TGT)
NCOMP = 4
BANDS4 = BANDS[:4]


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=500, tol=1e-3,
                                            class_weight="balanced", C=1.0))


def subj_cov(path: Path) -> np.ndarray:
    import mne
    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    names = list(raw.ch_names)
    idx = [names.index(c) for c in CH if c in names]
    raw.pick([names[i] for i in idx])
    raw.resample(FS_TGT, verbose="ERROR")
    d = raw.get_data().astype(np.float64)
    raw.close()
    Cs = []
    for lo, hi in BANDS4:
        sos = butter(4, [lo, hi], btype="bandpass", fs=FS_TGT, output="sos")
        x = sosfiltfilt(sos, d, axis=1)
        n = x.shape[1] // EPOCH
        X = x[:, :n * EPOCH].reshape(len(CH), n, EPOCH).transpose(1, 0, 2)
        X = X - X.mean(axis=2, keepdims=True)
        C = np.einsum("nct,ndt->ncd", X, X) / (EPOCH - 1)
        Cm = C.mean(axis=0)
        Cm += 1e-5 * np.trace(Cm) / len(CH) * np.eye(len(CH))
        Cs.append(Cm)
    return np.stack(Cs)  # (4,19,19)


def filters(Ctr: np.ndarray, ytr: np.ndarray) -> np.ndarray:
    """训练被试协方差 → 每带 3 类 × NCOMP 个滤波器 (4,3*NCOMP,19)。"""
    out = []
    for b in range(Ctr.shape[1]):
        Cb = Ctr[:, b]
        Wb = []
        for c in range(3):
            Cc = Cb[ytr == c].mean(axis=0)
            Cr = Cb[ytr != c].mean(axis=0)
            w, V = np.linalg.eigh(np.linalg.solve(Cc + Cr + 1e-6 * np.eye(len(CH)), Cc))
            order = np.argsort(w)[::-1]
            picks = list(order[:NCOMP // 2]) + list(order[-NCOMP // 2:])
            Wb.append(V[:, picks].T)                      # (NCOMP,19)
        out.append(np.concatenate(Wb, axis=0))            # (3*NCOMP,19)
    return np.stack(out)                                  # (4,3*NCOMP,19)


def csp_feats(C: np.ndarray, W: np.ndarray) -> np.ndarray:
    """C (4,19,19) 被试均值协方差；W (4,3*NCOMP,19) → log(wᵀ C w)（48 维）。"""
    feats = []
    for b in range(C.shape[0]):
        wc = W[b] @ C[b] @ W[b].T                         # (3*NCOMP,3*NCOMP)
        feats.append(np.log(np.clip(np.diag(wc), 1e-12, None)))
    return np.concatenate(feats)


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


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
    args = ap.parse_args(argv)
    t0 = time.time()
    items = subjects()
    y = np.array([it["group"] for it in items])
    F = np.load(args.raw_feats)
    base = np.concatenate([F["zsubj"], F["mean"]], axis=1)
    C = []
    for k, it in enumerate(items, 1):
        C.append(subj_cov(it["path"]))
        if k % 10 == 0 or k == len(items):
            print(f"  cov {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    C = np.stack(C)                                       # (subj,4,19,19)
    n = len(y)

    def fold_features(W):
        return np.stack([csp_feats(C[j], W) for j in range(n)])

    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    out = {"schema": "adftd_csp_dev/v1",
           "scope": "ADFTD 3 类 dev-only：被试级协方差 FBCSP-lite；无 test 评分",
           "protocol": {"epoch": "2 s / 256 Hz", "bands": BANDS4, "ncomp": NCOMP,
                        "features": "log(w^T C_sub w)，4 带×3 类×4 滤波=48",
                        "clf": "logreg(C=1, balanced)", "splits": "70/30 + LOSO(88)"},
           "results": {}}

    preds = {}
    for name, use_base in (("csp", False), ("base+csp", True)):
        # 70/30：用训练集拟合 W，特征对 61+27 一起算
        W = filters(C[tr], y[tr])
        Xall = fold_features(W)
        Xeval = np.concatenate([base, Xall], axis=1) if use_base else Xall
        p30 = clf().fit(Xeval[tr], y[tr]).predict(Xeval[te])
        # LOSO
        pr = np.empty(n, dtype=int)
        for i in range(n):
            m = np.arange(n) != i
            Wi = filters(C[m], y[m])
            Xi = fold_features(Wi)
            Xe = np.concatenate([base, Xi], axis=1) if use_base else Xi
            pr[i] = int(clf().fit(Xe[m], y[m]).predict(Xe[i:i + 1])[0])
        preds[name] = pr
        out["results"][name] = {"dim": int(Xall.shape[1]) if not use_base else int(base.shape[1] + Xall.shape[1]),
                                "7030": metrics(y[te], p30), "loso": metrics(y, pr)}
        print(f"{name:10s} 70/30 {out['results'][name]['7030']['ba']:.4f} "
              f"LOSO {out['results'][name]['loso']['ba']:.4f}", flush=True)
    # base 参照
    pr = np.empty(n, dtype=int)
    for i in range(n):
        m = np.arange(n) != i
        pr[i] = int(clf().fit(base[m], y[m]).predict(base[i:i + 1])[0])
    out["results"]["base"] = {"dim": int(base.shape[1]),
                              "7030": metrics(y[te], clf().fit(base[tr], y[tr]).predict(base[te])),
                              "loso": metrics(y, pr)}
    out["paid"] = {"csp_vs_base": paired_ci(y, preds["csp"], pr),
                   "base+csp_vs_base": paired_ci(y, preds["base+csp"], pr)}
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    np.savez_compressed(p.parent / "csp_cov.npz", C=C, y=y)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
