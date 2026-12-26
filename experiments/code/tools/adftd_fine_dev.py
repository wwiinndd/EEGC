#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_fine_dev.py — ADFTD 第十四轮：细粒度频带（8 带）与被试级聚合（dev-only）。

动机：固定 5 带（1-4/4-8/8-13/13-30/30-45）把 δ/θ 与 α/β 的边界画得很粗；AD 的“慢化”与
α 峰频下移可能落在 5 带内部的细分结构里。本轮只换**频带划分**，其余口径不变：
  - 8 带：1-4 / 4-6 / 6-8 / 8-10 / 10-13 / 13-20 / 20-30 / 30-45；
  - 特征：zsubj(8×19) ⊕ mean(8×19)（304 维）；另给相对功率版本；
  - 对照：同管线 5 带 base（应复现 .6601）；8 带 + 5 带拼接；
  - 划分：70/30 + LOSO(88) + 嵌套选型（{5带, 8带, 8+5, 8带rel}）。
**test 不参与**。用法：`.venv/bin/python tools/adftd_fine_dev.py --out runs/<rid>/adftd_fine.json`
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
from adftd_rf import BANDS, CH, subjects  # noqa: E402

SEG = 256
BANDS8 = [(1.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, 10.0), (10.0, 13.0),
          (13.0, 20.0), (20.0, 30.0), (30.0, 45.0)]


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


def bp(segs: np.ndarray, bands) -> np.ndarray:
    f, psd = welch(segs, fs=FS_TGT, nperseg=SEG, noverlap=0, axis=-1)
    out = np.empty((len(segs), len(bands), segs.shape[1]), dtype=np.float64)
    for b, (lo, hi) in enumerate(bands):
        out[:, b] = np.log10(psd[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-20)
    return out


def z_of(A):
    mu = A.mean(axis=(0, 2), keepdims=True)
    sd = A.std(axis=(0, 2), keepdims=True) + 1e-9
    return ((A - mu) / sd).mean(axis=0).reshape(-1)


def rel_of(A):
    return (A - A.mean(axis=1, keepdims=True)).mean(axis=0).reshape(-1)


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
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    items = subjects()
    y = np.array([it["group"] for it in items])
    per = []
    for k, it in enumerate(items, 1):
        import mne
        raw = mne.io.read_raw_eeglab(str(it["path"]), preload=True, verbose="ERROR")
        names = list(raw.ch_names)
        idx = [names.index(c) for c in CH if c in names]
        raw.pick([names[i] for i in idx])
        raw.resample(FS_TGT, verbose="ERROR")
        d = raw.get_data().astype(np.float64)
        raw.close()
        n = d.shape[1] // SEG
        X = d[:, :n * SEG].reshape(len(CH), n, SEG).transpose(1, 0, 2)
        A5 = bp(X, BANDS)
        A8 = bp(X, BANDS8)
        per.append({"base5": np.concatenate([z_of(A5), A5.mean(axis=0).reshape(-1)]),
                    "fine8": np.concatenate([z_of(A8), A8.mean(axis=0).reshape(-1)]),
                    "fine8_rel": rel_of(A8),
                    "z8": z_of(A8), "m8": A8.mean(axis=0).reshape(-1)})
        if k % 10 == 0 or k == len(items):
            print(f"  {k}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    P = {k: np.stack([p[k] for p in per]) for k in per[0]}
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    sets = {
        "base5": P["base5"],
        "fine8": P["fine8"],
        "fine8+base5": np.concatenate([P["fine8"], P["base5"]], axis=1),
        "fine8_rel": P["fine8_rel"],
    }
    out = {"schema": "adftd_fine_dev/v1",
           "scope": "ADFTD 3 类 dev-only：8 带细粒度频带；无 test 评分",
           "protocol": {"segment": "1 s / 256 Hz", "bands5": BANDS, "bands8": BANDS8,
                        "clf": "logreg(C=1, balanced)", "splits": "70/30 + LOSO(88)",
                        "nested": "外层 LOSO；内层 StratifiedGroupKFold(5, seed=0) 选候选"},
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
    out["paid"]["vs_base5"] = {n: paired_ci(y, p, preds["base5"])
                               for n, p in preds.items() if n != "base5"}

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
                     "paired_vs_base5": paired_ci(y, pred_n, preds["base5"])}
    print("nested LOSO", round(out["nested"]["loso"]["ba"], 4), dict(Counter(chosen)), flush=True)
    out["elapsed_s"] = round(time.time() - t0, 1)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    np.savez_compressed(p.parent / "fine_feats.npz", **P, y=y)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
