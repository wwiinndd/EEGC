#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_zsubj2_dev.py — ADFTD 第三轮：被试内 z 的扩展（段长 / 与原始 mean 拼接 / 集成）。

背景：`adftd-hier-2026-11-17.md` 里 zsubj（1 s 段、被试内 z 后平均）+ logreg 在 LOSO 上
BA **.6546**（对照 .5525），但 70/30 上不成立。本轮把这个效应拆开：
  1. **段长**：1 s vs 10 s 的 zsubj（10 s 只有 59 段/人，归一化统计量更吵）；
  2. **信息组合**：zsubj(95) ⊕ raw mean(95) —— 既保留绝对水平又有被试内形状；
  3. **模型**：logreg / SVM / 两者概率平均（集成）；
  4. 另外给"被试内 z + 段级概率平均"口径。
划分与第一轮相同：分层 70/30（同 adftd_rf 切分）与 LOSO(88)；被试 bootstrap CI + 配对 Δ（对照 mean+logreg）。
无 test 评分。用法：`.venv/bin/python tools/adftd_zsubj2_dev.py --out runs/<rid>/adftd_zsubj2.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import CLASSES, subject_feats, split_7030  # noqa: E402
from adftd_rf import subjects  # noqa: E402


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


def zsubj(A: np.ndarray) -> np.ndarray:
    mu = A.mean(axis=(0, 2), keepdims=True)
    sd = A.std(axis=(0, 2), keepdims=True) + 1e-9
    return ((A - mu) / sd).mean(axis=0).reshape(-1)


def vecs(feats, seg: str) -> dict[str, np.ndarray]:
    Z = {
        "zsubj": np.stack([zsubj(f[seg]) for f in feats]),
        "mean": np.stack([f[seg].mean(axis=0).reshape(-1) for f in feats]),
    }
    Z["zsubj+mean"] = np.concatenate([Z["zsubj"], Z["mean"]], axis=1)
    return Z


def metrics(y, pred):
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {CLASSES[k]: float(rec[k]) for k in range(3)}}


def run_flat(Z, ys, tr, te, kind):
    if kind == "ens":
        p = np.mean([proba(clf(k).fit(Z[tr], ys[tr]), Z[te]) for k in ("logreg", "svm")], axis=0)
        return p.argmax(1)
    return clf(kind).fit(Z[tr], ys[tr]).predict(Z[te])


def loso(Z, ys, kind):
    pr = np.empty(len(ys), dtype=int)
    for i in range(len(ys)):
        m = np.arange(len(ys)) != i
        pr[i] = int(run_flat(Z, ys, m, np.array([i]), kind)[0])
    return pr


def boot_ci(y, pred, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        v.append(balanced_accuracy_score(y[i], pred[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    items = subjects()
    feats = [subject_feats(it["path"]) for it in items]
    ys = np.array([it["group"] for it in items])
    tr, te = split_7030(items)
    tr, te = np.array(tr), np.array(te)
    out = {"schema": "adftd_zsubj2_dev/v1",
           "scope": "ADFTD 3 类 dev-only；70/30（同 adftd_rf 切分）与 LOSO(88)；无 test 评分",
           "results": {}}
    preds = {}
    for seg in ("1s", "10s"):
        Z = vecs(feats, seg)
        for fname, Zf in Z.items():
            for kind in ("logreg", "svm", "ens"):
                key = f"{seg}_{fname}_{kind}"
                pred_te = run_flat(Zf, ys, tr, te, kind)
                r30 = metrics(ys[te], pred_te)
                pred_l = loso(Zf, ys, kind)
                rl = metrics(ys, pred_l)
                rl["ba_ci95_subject_bootstrap"] = boot_ci(ys, pred_l)
                out["results"][key] = {"7030": r30, "loso": rl,
                                       "features": Zf.shape[1], "transductive": True}
                preds[key] = (pred_te, pred_l)
                print(f"{key:26s} 70/30 {r30['ba']:.4f}  LOSO {rl['ba']:.4f} "
                      f"[{rl['ba_ci95_subject_bootstrap'][0]:.3f},"
                      f"{rl['ba_ci95_subject_bootstrap'][1]:.3f}]", flush=True)

    # 配对 bootstrap：每个配置 vs 1s_mean_logreg
    base_key = "1s_mean_logreg"
    base_l, base_30 = preds[base_key][1], preds[base_key][0]
    rng = np.random.default_rng(0)
    out["paired_loso"] = {}
    for k, (p30, pl) in preds.items():
        d = []
        for _ in range(2000):
            i = rng.integers(0, len(ys), len(ys))
            if len(np.unique(ys[i])) < 2:
                continue
            d.append(balanced_accuracy_score(ys[i], pl[i]) - balanced_accuracy_score(ys[i], base_l[i]))
        out["paired_loso"][k] = {
            "delta": float(balanced_accuracy_score(ys, pl) - balanced_accuracy_score(ys, base_l)),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    best = max(out["results"].items(), key=lambda kv: kv[1]["loso"]["ba"])
    out["baseline"] = {"config": base_key, "loso": out["results"][base_key]["loso"],
                       "7030": out["results"][base_key]["7030"]}
    out["best"] = {"config": best[0], "loso": best[1]["loso"], "7030": best[1]["7030"],
                   "paired_vs_baseline": out["paired_loso"][best[0]]}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("best", best[0], "LOSO", round(best[1]["loso"]["ba"], 4),
          "paired", out["paired_loso"][best[0]], flush=True)
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
