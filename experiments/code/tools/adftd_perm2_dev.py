#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_perm2_dev.py — ADFTD 特征块置换检验（通用版，dev-only）。

用于 `adftd_ftrbank_dev.py` 产出的 `feats.npz`：给定基座块与候选新增块，检验
"新增块是否携带超出基座的增量类信息"。
  - 观察值：X = [base 块, new 块]，LOSO(88) + logreg 的 BA；
  - 零分布：把 **new 块的被试行** 用同一置换打乱（base 与折固定），重算 BA；
  - p = (1 + #{null ≥ obs}) / (N + 1)（单侧；H1：new 块有用）。
**test 不参与**。用法：
  `.venv/bin/python tools/adftd_perm2_dev.py --feats runs/<rid>/feats.npz \
       --base zsubj,mean --new tan_ea --n-perm 500 --out runs/<rid>/perm_<block>.json`
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))


def ba_loso(X: np.ndarray, y: np.ndarray) -> float:
    pred = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pred[i] = int(clf().fit(X[m], y[m]).predict(X[i:i + 1])[0])
    return float(balanced_accuracy_score(y, pred))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--base", required=True, help="逗号分隔的基座块名，如 zsubj,mean")
    ap.add_argument("--new", required=True, help="逗号分隔的新增块名，如 tan_ea")
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    d = np.load(args.feats)
    y = d["y"]
    base = np.concatenate([d[k] for k in args.base.split(",")], axis=1)
    new = np.concatenate([d[k] for k in args.new.split(",")], axis=1)
    print(f"base {base.shape} new {new.shape} n={len(y)}", flush=True)

    ba_base = ba_loso(base, y)
    ba_obs = ba_loso(np.concatenate([base, new], axis=1), y)
    print(f"obs BA(base) {ba_base:.4f}  BA(base+new) {ba_obs:.4f} "
          f"delta {ba_obs - ba_base:+.4f} ({time.time() - t0:.0f}s)", flush=True)

    rng = np.random.default_rng(0)
    null = []
    for k in range(args.n_perm):
        perm = rng.permutation(len(y))
        null.append(ba_loso(np.concatenate([base, new[perm]], axis=1), y))
        if (k + 1) % 100 == 0:
            print(f"  perm {k + 1}/{args.n_perm} ({time.time() - t0:.0f}s)", flush=True)
    null = np.asarray(null)
    p = float((1 + int((null >= ba_obs).sum())) / (len(null) + 1))
    out = {"schema": "adftd_perm2_dev/v1",
           "scope": "ADFTD 3 类 dev-only：特征块置换检验；无 test 评分",
           "feats": str(args.feats), "base_blocks": args.base.split(","),
           "new_blocks": args.new.split(","),
           "protocol": {"cv": "LOSO(88)", "clf": "logreg(C=1, balanced)",
                        "permutation": "打乱新增块被试行（base 与折固定）",
                        "n_perm": len(null), "one_sided": True},
           "observed": {"ba_base": ba_base, "ba_base_plus_new": ba_obs,
                        "delta": float(ba_obs - ba_base)},
           "null_distribution": {"mean": float(null.mean()), "sd": float(null.std(ddof=1)),
                                 "p95": float(np.percentile(null, 95)),
                                 "max": float(null.max())},
           "p_value": p,
           "verdict": ("新增块携带增量信息" if p <= 0.05 else
                       "未能证明新增块携带增量信息"),
           "elapsed_s": round(time.time() - t0, 1)}
    pth = Path(args.out)
    pth.parent.mkdir(parents=True, exist_ok=True)
    pth.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"p {p:.4f} -> {out['verdict']}", flush=True)
    print("wrote", pth, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
