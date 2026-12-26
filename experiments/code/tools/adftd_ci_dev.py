#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_ci_dev.py — ADFTD 补充证据：2 类副线的 CI + 3 类嵌套的配对检验（dev-only）。

`adftd_spatial_dev.py`（exp219）只给了点估计。本脚本补：
  1. **2 类 A/C 副线**（65 人，剔除 F）：ref 特征的 LOSO 预测 → 被试 bootstrap 95% CI、
     Kappa/wF1/逐类 recall；
  2. **3 类嵌套 LOSO**（在 {ref, car} 里选）与固定 ref 的**配对 bootstrap**（同一批 88 人），
     判断 .7005 vs .6601 是否只是选择波动。
**test 不参与**。用法：`.venv/bin/python tools/adftd_ci_dev.py --out runs/<rid>/adftd_ci.json`
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_spatial_dev import clf, load_feats
from adftd_rf import subjects

CLASSES = ["C", "A", "F"]


def metrics(y, pred) -> dict:
    rec = recall_score(y, pred, labels=None, average=None, zero_division=0)
    return {"n": int(len(y)), "ba": float(balanced_accuracy_score(y, pred)),
            "kappa": float(cohen_kappa_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_class_recall": {str(k): float(v) for k, v in enumerate(rec)}}


def loso(X, y):
    pr = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pr[i] = int(clf().fit(X[m], y[m]).predict(X[i:i + 1])[0])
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
    ys = np.array([it["group"] for it in items])
    Xref = np.stack([load_feats(it["path"], "ref") for it in items])
    print(f"ref feats {Xref.shape}", flush=True)

    # ---- 1) 2 类 A/C 副线：LOSO + bootstrap CI ----
    sub = np.isin(ys, [0, 1])
    y2 = (ys[sub] == 1).astype(int)
    X2 = Xref[sub]
    p2 = loso(X2, y2)
    out = {"schema": "adftd_ci_dev/v1",
           "scope": "ADFTD dev-only：2 类副线 CI + 3 类嵌套配对检验；无 test 评分",
           "two_class_ac": {"n": int(sub.sum()),
                            "groups": {"C(HM)": int((y2 == 0).sum()),
                                       "A(AD)": int((y2 == 1).sum())},
                            "loso": metrics(y2, p2),
                            "ba_ci95_subject_bootstrap": boot_ci(y2, p2)}}
    print("2class ref LOSO", round(out["two_class_ac"]["loso"]["ba"], 4),
          out["two_class_ac"]["ba_ci95_subject_bootstrap"], flush=True)

    # ---- 2) 3 类：ref 固定 vs 嵌套（{ref, car}）配对 ----
    Xcar = np.stack([load_feats(it["path"], "car") for it in items])
    parts = {"ref": Xref, "car": Xcar}
    pr_ref = loso(Xref, ys)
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
    rng = np.random.default_rng(0)
    d = []
    for _ in range(2000):
        j = rng.integers(0, len(ys), len(ys))
        if len(np.unique(ys[j])) < 2:
            continue
        d.append(balanced_accuracy_score(ys[j], pred[j])
                 - balanced_accuracy_score(ys[j], pr_ref[j]))
    from collections import Counter
    out["three_class_nested_vs_ref"] = {
        "ref_loso": metrics(ys, pr_ref),
        "nested_loso": metrics(ys, pred),
        "nested_chosen": dict(Counter(chosen)),
        "paired_delta": float(balanced_accuracy_score(ys, pred)
                              - balanced_accuracy_score(ys, pr_ref)),
        "paired_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    print("3class nested", round(out["three_class_nested_vs_ref"]["nested_loso"]["ba"], 4),
          "delta", round(out["three_class_nested_vs_ref"]["paired_delta"], 4),
          out["three_class_nested_vs_ref"]["paired_ci95"], flush=True)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
