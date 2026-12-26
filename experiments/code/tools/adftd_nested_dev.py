#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_nested_dev.py — ADFTD 第四轮：新特征（熵/自相关）+ 嵌套 LOSO 选型（dev-only）。

背景：`adftd-hier-2026-11-17.md` 的 dev 最好 = 1 s / 256 Hz / 被试内 z ⊕ raw mean / logreg，
LOSO **.6601 [.552,.755]**、70/30 **.6681**；但 18 个配置在同一 LOSO 上比较，有选择偏差。
本轮两件事：
  1. 在 zsubj⊕mean 之上再试 `sd`（被试内波动）、`band-wise spectral entropy`、`lag-1 autocorr`；
  2. **嵌套 LOSO**：外层留一被试只评估；内层 5 折（按被试分组）在候选配置里选 → 无选择偏差估计。
口径：1 s 段 / 256 Hz / 重采样；被试级特征；logreg（嵌套内层固定 logreg，避免嵌套过慢）；
      SVM/集成只在固定配置口径里报。**无 test 评分**。
用法：`.venv/bin/python tools/adftd_nested_dev.py --out runs/<rid>/adftd_nested.json`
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
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, FS_TGT, split_7030, subject_feats  # noqa: E402
from adftd_rf import BANDS, CH, subjects  # noqa: E402


def clf(kind: str):
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(C=3.0, gamma="scale", class_weight="balanced"))
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


def proba(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)
    d = m.decision_function(X)
    d = d - d.max(axis=1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(axis=1, keepdims=True)


def seg_stats(A: np.ndarray) -> dict[str, np.ndarray]:
    """A: (nseg, 5, 19) bandpower → 被试级聚合所需的各统计量。"""
    d = {}
    d["mean"] = A.mean(axis=0)
    d["median"] = np.median(A, axis=0)
    d["sd"] = A.std(axis=0)
    mu = A.mean(axis=(0, 2), keepdims=True)
    sd = A.std(axis=(0, 2), keepdims=True) + 1e-9
    d["zsubj"] = ((A - mu) / sd).mean(axis=0)
    # lag-1 autocorrelation（沿时间：用段序列，解码"状态稳定性"）
    Z = (A - A.mean(axis=0, keepdims=True)) / (A.std(axis=0, keepdims=True) + 1e-9)
    d["ac1"] = (Z[1:] * Z[:-1]).mean(axis=0)
    return d


def band_entropy(A: np.ndarray) -> np.ndarray:
    """频带功率分布熵：(nseg,5带,19导) log bandpower → (nseg,19)。

    先转回线性功率，按 5 个频带归一化成分布，再算熵并用 log(5) 归一（0=单带占满，1=均匀）。
    """
    P = np.power(10.0, A.astype(np.float64))
    q = P / (P.sum(axis=1, keepdims=True) + 1e-30)
    H = -(q * np.log(q + 1e-30)).sum(axis=1) / np.log(P.shape[1])
    return np.nan_to_num(H, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)


def build(feats: list[dict]) -> dict[str, np.ndarray]:
    per = {"mean": [], "median": [], "sd": [], "zsubj": [], "ac1": [], "entropy": []}
    for f in feats:
        A = f["1s"].astype(np.float64)
        st = seg_stats(A)
        for k in ("mean", "median", "sd", "zsubj", "ac1"):
            per[k].append(st[k].reshape(-1))
        per["entropy"].append(band_entropy(f["1s"]).mean(axis=0).reshape(-1))
    return {k: np.stack(v) for k, v in per.items()}


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


CANDIDATES = [
    ("zsubj+mean", ("zsubj", "mean")),
    ("zsubj+mean+sd", ("zsubj", "mean", "sd")),
    ("zsubj+mean+entropy", ("zsubj", "mean", "entropy")),
    ("zsubj+mean+ac1", ("zsubj", "mean", "ac1")),
    ("zsubj+mean+entropy+ac1", ("zsubj", "mean", "entropy", "ac1")),
    ("mean+median+sd", ("mean", "median", "sd")),
]


def Z(parts: dict[str, np.ndarray], keys) -> np.ndarray:
    return np.concatenate([parts[k] for k in keys], axis=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    items = subjects()
    feats = [subject_feats(it["path"]) for it in items]
    ys = np.array([it["group"] for it in items])
    parts = build(feats)
    print("parts " + ", ".join(f"{k}{v.shape}" for k, v in parts.items()), flush=True)
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    out = {"schema": "adftd_nested_dev/v1",
           "scope": "ADFTD 3 类 dev-only；70/30 + LOSO + 嵌套 LOSO；无 test 评分",
           "protocol": {"segment": "1 s / 256 Hz", "nested_outer": "LOSO(88)",
                        "nested_inner": "StratifiedGroupKFold(5) 按被试用分组，固定 logreg",
                        "candidates": [c[0] for c in CANDIDATES]},
           "results": {}, "nested": {}}
    loso_pred = {}
    for name, keys in CANDIDATES:
        X = Z(parts, keys)
        for kind in ("logreg", "svm"):
            pred = clf(kind).fit(X[tr], ys[tr]).predict(X[te])
            r30 = metrics(ys[te], pred)
            pl = np.empty(len(ys), dtype=int)
            for i in range(len(ys)):
                m = np.arange(len(ys)) != i
                pl[i] = int(clf(kind).fit(X[m], ys[m]).predict(X[i:i + 1])[0])
            rl = metrics(ys, pl)
            out["results"][f"{name}_{kind}"] = {"7030": r30, "loso": rl}
            if kind == "logreg":
                loso_pred[name] = pl
            print(f"{name:26s} {kind:6s} 70/30 {r30['ba']:.4f} LOSO {rl['ba']:.4f}", flush=True)

    # 嵌套 LOSO：外层留一被试，内层 5 折选候选（固定 logreg）
    pred_nested = np.empty(len(ys), dtype=int)
    chosen = []
    for i in range(len(ys)):
        outer = np.arange(len(ys)) != i
        idx = np.where(outer)[0]
        yin = ys[idx]
        sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
        scores = {}
        for name, keys in CANDIDATES:
            X = Z(parts, keys)
            p = np.empty(len(idx), dtype=int)
            for itr, ite in sgk.split(X[idx], yin, groups=idx):
                p[ite] = clf("logreg").fit(X[idx][itr], yin[itr]).predict(X[idx][ite])
            scores[name] = float(balanced_accuracy_score(yin, p))
        best = max(scores.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        keys = dict(CANDIDATES)[best]
        X = Z(parts, keys)
        pred_nested[i] = int(clf("logreg").fit(X[outer], ys[outer]).predict(X[i:i + 1])[0])
    out["nested"]["loso"] = metrics(ys, pred_nested)
    from collections import Counter
    out["nested"]["chosen_counts"] = dict(Counter(chosen))
    base = out["results"]["zsubj+mean_logreg"]["loso"]["ba"]
    out["nested"]["delta_vs_fixed_best"] = float(out["nested"]["loso"]["ba"] - base)
    print("nested LOSO", round(out["nested"]["loso"]["ba"], 4),
          "chosen", out["nested"]["chosen_counts"], flush=True)

    # 配对 bootstrap（固定 zsubj+mean logreg vs 嵌套）
    rng = np.random.default_rng(0)
    d = []
    pb = loso_pred["zsubj+mean"]
    for _ in range(2000):
        j = rng.integers(0, len(ys), len(ys))
        if len(np.unique(ys[j])) < 2:
            continue
        d.append(balanced_accuracy_score(ys[j], pred_nested[j])
                 - balanced_accuracy_score(ys[j], pb[j]))
    out["nested"]["paired_vs_zsubj_mean"] = {
        "delta": float(balanced_accuracy_score(ys, pred_nested)
                       - balanced_accuracy_score(ys, pb)),
        "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    best_fixed = max(out["results"].items(), key=lambda kv: kv[1]["loso"]["ba"])
    out["best_fixed"] = {"config": best_fixed[0], **best_fixed[1]}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("best fixed", best_fixed[0], round(best_fixed[1]["loso"]["ba"], 4), flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
