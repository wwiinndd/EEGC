#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_selstab_dev.py — ADFTD 校准/选型稳定性复核（dev-only）。

背景：`adftd_calib_dev.py` 的嵌套 LOSO 选型给出 **.7023**（12 个分类器配置，内层 5 折、seed=0），
比任何固定配置（最高 .6746）高 2.8 pp。本脚本检验这个数字是不是内层折/候选集大小的偶然：
  1. 同一候选集、内层 5 折，换 inner seed = 1/2（外层 LOSO 不变）→ 看 BA 分布；
  2. 缩小候选集（预注册式：{logreg_C1, kbest30, pca40}）→ 看"候选集越大越乐观"是否成立；
  3. 内层 10 折（seed=0）→ 选择更稳时是否仍高。
所有口径都是外层 LOSO(88)，**test 不参与**。
用法：`.venv/bin/python tools/adftd_selstab_dev.py --feats <feats.npz> --out <json>`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adftd_calib_dev import CONFIGS, proba  # noqa: E402


def nested(X, y, cand, folds, seed):
    pred = np.empty(len(y), dtype=int)
    chosen = []
    for i in range(len(y)):
        outer = np.arange(len(y)) != i
        idx = np.where(outer)[0]
        sgk = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        sc = {}
        for name in cand:
            p = np.empty((len(idx), 3))
            for itr, ite in sgk.split(X[idx], y[idx], groups=idx):
                p[ite] = proba(CONFIGS[name]().fit(X[idx][itr], y[idx][itr]), X[idx][ite])
            sc[name] = float(balanced_accuracy_score(y[idx], p.argmax(axis=1)))
        best = max(sc.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        pred[i] = int(CONFIGS[best]().fit(X[outer], y[outer]).predict(X[i:i + 1])[0])
    return float(balanced_accuracy_score(y, pred)), dict(Counter(chosen))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    t0 = time.time()
    d = np.load(args.feats)
    y = d["y"]
    X = np.concatenate([d["zsubj"], d["mean"]], axis=1)
    all_cands = list(CONFIGS)
    small = ["logreg_C1", "kbest30_logreg", "pca40_logreg"]
    runs = []
    for tag, cand, folds, seed in (
            ("all/5fold/seed1", all_cands, 5, 1),
            ("all/5fold/seed2", all_cands, 5, 2),
            ("small/5fold/seed0", small, 5, 0),
            ("all/10fold/seed0", all_cands, 10, 0)):
        ba, chosen = nested(X, y, cand, folds, seed)
        runs.append({"config": tag, "n_candidates": len(cand), "folds": folds, "seed": seed,
                     "loso_ba": ba, "chosen_counts": chosen})
        print(f"{tag:18s} n={len(cand):2d} LOSO {ba:.4f} ({time.time() - t0:.0f}s)", flush=True)
    out = {"schema": "adftd_selstab_dev/v1",
           "scope": "ADFTD 3 类 dev-only：嵌套选型稳定性；无 test 评分",
           "protocol": {"features": "base = zsubj⊕mean（1 s / 256 Hz）", "outer": "LOSO(88)",
                        "reference_all5fold_seed0": 0.7023},
           "runs": runs}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", p, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
