#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stew_r2.py — STEW R v2：连续规则分数（train-only 校准，test 一次）。

R v1 失败诊断（notes/stew-rf-2026-11-13.md）：
  - 4 条规则等权投票 + 阈值 .25 过判高；
  - engagement 无信号；
  - 全局相对功率丢掉绝对功率。
R v2：
  - 只用 train 上 AUC 最高的两条：theta（绝对，全局）、theta−alpha（绝对）；
  - 连续 z-score：score = z(theta) + z(theta−alpha)；
  - 阈值在 train 文件级 BA 上选；test 只跑一次（开发估计）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.stew_rf import files, feats  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="STEW R v2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rows = []
    for it in files():
        F = feats(it["path"])
        f = F.mean(axis=0)  # (5,14) file-level mean
        rows.append({"s": it["subject"], "y": it["y"], "theta": float(f[1].mean()),
                     "ta": float(f[1].mean() - f[2].mean())})
    tr = [r for r in rows if r["s"] <= 36]
    te = [r for r in rows if r["s"] >= 37]
    mu_t = float(np.mean([r["theta"] for r in tr])); sd_t = float(np.std([r["theta"] for r in tr]))
    mu_a = float(np.mean([r["ta"] for r in tr])); sd_a = float(np.std([r["ta"] for r in tr]))
    score = lambda r: (r["theta"] - mu_t) / sd_t + (r["ta"] - mu_a) / sd_a
    cand = np.linspace(min(score(r) for r in tr), max(score(r) for r in tr), 101)
    t, tr_ba = max(((float(t), float(balanced_accuracy_score([r["y"] for r in tr], [int(score(r) >= t) for r in tr])))
                    for t in cand), key=lambda x: x[1])
    yt = [r["y"] for r in te]; sc = [score(r) for r in te]; yp = [int(x >= t) for x in sc]
    out = {
        "schema": "stew_r2/v1",
        "rule": "score = z(theta_abs) + z(theta_abs - alpha_abs); threshold from train file-level BA",
        "z_stats_train": {"theta_mean": mu_t, "theta_std": sd_t, "ta_mean": mu_a, "ta_std": sd_a},
        "threshold": t,
        "train": {"ba": tr_ba, "auc": float(roc_auc_score([r["y"] for r in tr], [score(r) for r in tr]))},
        "test": {"ba": float(balanced_accuracy_score(yt, yp)), "auc": float(roc_auc_score(yt, sc)),
                 "recall_lo": float(recall_score(yt, yp, pos_label=0)),
                 "recall_hi": float(recall_score(yt, yp, pos_label=1)), "n_files": len(yt)},
        "caveat": "R v2 是对 R v1 失败诊断后的修复；test 已在 R v1 用过，本结果算开发估计",
    }
    p = Path(args.out); p.mkdir(parents=True, exist_ok=True)
    (p / "stew_r2.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
