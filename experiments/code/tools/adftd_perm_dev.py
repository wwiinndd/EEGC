#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_perm_dev.py — ADFTD 3 类：+grad 特征的置换检验（dev-only，确认"边缘"是否信号）。

问题：`EXP-180` 里 +grad 把 LOSO 从 .6601 提到 .6808，但配对 bootstrap CI 下界触 0。
本轮用**特征块置换检验**直接问："梯度块是否携带超出基座的类信息？"
  - 观察值：X = [base(190 维 zsubj⊕mean), grad(10 维)]，在固定 CV 上算 BA（5 折 × seed∈{0,1,2} 平均）；
  - 零分布：把 **grad 块的行顺序**随机置换 N 次（base 不动、折不变），同样流程算 BA；
  - p = (1 + #{perm_BA ≥ obs_BA}) / (N + 1)（单侧，H1：grad 有用）。
置换打乱"梯度与标签的对应"但保留其边缘分布与 CV 折，因此检验的是 grad 块的增量信息。
**test 不参与**。用法：`.venv/bin/python tools/adftd_perm_dev.py --out runs/<rid>/perm.json`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_1s_dev import subject_feats  # noqa: E402
from adftd_rf import subjects  # noqa: E402
from adftd_subtype_dev import clf, engine  # noqa: E402

SEEDS = [0, 1, 2]


def ba_cv(X: np.ndarray, y: np.ndarray) -> float:
    """与 EXP-180 一致的口径：LOSO（留一被试），88 折。"""
    pred = np.empty(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pred[i] = int(clf("logreg").fit(X[m], y[m]).predict(X[i:i + 1])[0])
    return float(balanced_accuracy_score(y, pred))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-perm", type=int, default=500)
    args = ap.parse_args(argv)
    t0 = time.time()
    items = subjects()
    feats = [subject_feats(it["path"]) for it in items]
    ys = np.array([it["group"] for it in items])
    per = [engine(f["1s"].astype(np.float64)) for f in feats]
    base = np.stack([np.concatenate([p["zsubj"], p["mean"]]) for p in per])
    grad = np.stack([p["grad"] for p in per])
    print(f"base {base.shape} grad {grad.shape} ({time.time()-t0:.0f}s)", flush=True)

    X_obs = np.concatenate([base, grad], axis=1)
    ba_obs = ba_cv(X_obs, ys)
    ba_base = ba_cv(base, ys)
    print(f"obs BA(base) {ba_base:.4f}  BA(base+grad) {ba_obs:.4f}", flush=True)

    rng = np.random.default_rng(0)
    null = []
    for k in range(args.n_perm):
        perm = rng.permutation(len(ys))
        X = np.concatenate([base, grad[perm]], axis=1)
        null.append(ba_cv(X, ys))
        if (k + 1) % 100 == 0:
            print(f"  perm {k+1}/{args.n_perm} ({time.time()-t0:.0f}s)", flush=True)
    null = np.asarray(null)
    p = float((1 + int((null >= ba_obs).sum())) / (len(null) + 1))
    out = {"schema": "adftd_perm_dev/v1",
           "scope": "ADFTD 3 类 dev-only：+grad 特征块的置换检验；无 test 评分",
           "protocol": {"cv": "LOSO(88)（与 EXP-180 的 .6601→.6808 同口径）",
                        "permutation": "打乱 grad 块的行（base 与 CV 折固定）",
                        "n_perm": len(null), "one_sided": True, "clf": "logreg"},
           "observed": {"ba_base": ba_base, "ba_base_plus_grad": ba_obs,
                        "delta": float(ba_obs - ba_base)},
           "null_distribution": {"mean": float(null.mean()), "sd": float(null.std(ddof=1)),
                                 "p95": float(np.percentile(null, 95)),
                                 "max": float(null.max()), "min": float(null.min())},
           "p_value": p,
           "verdict": ("grad 块携带增量信息" if p <= 0.05 else
                       "未能证明 grad 块携带增量信息（与边缘证据一致）"),
           "elapsed_s": round(time.time() - t0, 1)}
    pth = Path(args.out)
    pth.parent.mkdir(parents=True, exist_ok=True)
    pth.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"delta {out['observed']['delta']:+.4f}  null mean {null.mean():.4f} sd {null.std(ddof=1):.4f} "
          f"p {p:.4f}  -> {out['verdict']}", flush=True)
    print("wrote", pth, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
