#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dl_score_test.py — 用户授权的 test 一次性评分（冻结预测后评分）。

顺序（`INV-035`）：
  1. 只用 **train** 拟合（C 由 `--C` 给定，选参只在 dev 做过）；
  2. 先在 val 上给出参考指标（不改任何东西）；
  3. 生成 train/val/test 的逐单位预测 → 写 `predictions.jsonl`；
  4. 计算**test 预测块**的 sha256 并写 `test_freeze.json`（时间戳先于评分）；
  5. **之后**才用 test 标签算指标 → 写结果；
  6. `--auth` 必须给用户授权语句，否则拒绝跑 test。

支持单位聚合：`--agg-unit` 给按时，把每个 unit（文件/被试/患者）内的窗概率取均值再 argmax
（Zyma/TUAB/HMC/TDBrain 的主口径），同时保留窗级指标。

用法：
    .venv-dl/bin/python tools/dl_score_test.py \
      --features runs/<rid>/features_dl_zyma.npz --out runs/<rid>/score_test.json \
      --group-key group --unit-key unit --split-key split --C 0.01 \
      --agg-unit --auth "用户 2026-11-19 授权 test"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _metrics(y, p, prob=None) -> dict:
    out = {
        "n": int(len(y)),
        "ba": float(balanced_accuracy_score(y, p)),
        "kappa": float(cohen_kappa_score(y, p)),
        "weighted_f1": float(f1_score(y, p, average="weighted")),
        "recall_per_class": [float(recall_score(y, p, labels=[k], average="macro",
                                                zero_division=0))
                             for k in sorted(np.unique(y))],
        "confusion": confusion_matrix(y, p).tolist(),
    }
    if prob is not None and len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, prob[:, 1]))
    return out


def agg_units(units, prob, y):
    uu = np.unique(units)
    p = np.stack([prob[units == u].mean(axis=0) for u in uu])
    yy = np.array([int(np.bincount(y[units == u]).argmax()) for u in uu])
    # 若同一 unit 标签不唯一，按窗标签多数取（并记录不一致数）
    inconsistent = int(sum(len(np.unique(y[units == u])) > 1 for u in uu))
    return uu, yy, p, inconsistent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", default=None)
    ap.add_argument("--y-key", default="y")
    ap.add_argument("--group-key", default="group")
    ap.add_argument("--unit-key", default="unit")
    ap.add_argument("--split-key", default="split")
    ap.add_argument("--C", type=float, required=True)
    ap.add_argument("--agg-unit", action="store_true")
    ap.add_argument("--auth", required=True, help="用户授权语句（写进结果）")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    d = np.load(args.features, allow_pickle=True)
    X = np.concatenate([d[k] for k in args.keys.split(",")], axis=1) if args.keys else \
        (d["X_emb"] if "X_emb" in d else np.concatenate(
            [d[k] for k in d.files if k.startswith("X_")], axis=1))
    X = X.astype(np.float64)
    y = np.asarray(d[args.y_key]).astype(int)
    units = np.asarray(d[args.unit_key])
    splits = np.asarray(d[args.split_key])
    if len(splits) != len(y):
        splits = splits[units]
    groups = np.asarray(d[args.group_key])
    if len(groups) != len(y):
        groups = groups[units]
    tr = splits == "train"
    va = splits == "val"
    te = splits == "test"
    if not te.any():
        sys.exit("[score_test] 没有 test 行；拒绝")

    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=args.C, max_iter=3000,
                                           class_weight="balanced"))
    clf.fit(X[tr], y[tr])
    prob = {}
    for s, m in (("train", tr), ("val", va), ("test", te)):
        prob[s] = clf.predict_proba(X[m]) if m.any() else np.zeros((0, 2))

    # 冻结：先写预测文件并记录 test 块 sha256
    pred_path = out.parent / "predictions_test.jsonl"
    lines = []
    for s, m in (("train", tr), ("val", va), ("test", te)):
        pp = prob[s]
        if not m.any():
            continue
        for i, row in enumerate(np.where(m)[0]):
            lines.append({"split": s, "unit": str(units[row]), "group": str(groups[row]),
                          "y_true": int(y[row]), "y_pred": int(pp[i].argmax()),
                          "prob": [round(float(v), 6) for v in pp[i]]})
    pred_path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    test_block = "\n".join(json.dumps(x) for x in lines if x["split"] == "test") + "\n"
    freeze = {
        "schema": "dl_test_freeze/v1",
        "predictions_file": str(pred_path),
        "test_block_sha256": hashlib.sha256(test_block.encode()).hexdigest(),
        "n_test_rows": int(te.sum()),
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "authorization": args.auth,
        "note": "sha256 在读取 test 标签评分之前计算；评分后再写 score。",
    }
    (out.parent / "test_freeze.json").write_text(
        json.dumps(freeze, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    res = {
        "schema": "dl_score_test/v1",
        "features": str(args.features),
        "C": args.C, "agg_unit": bool(args.agg_unit),
        "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()),
        "authorization": args.auth,
        "window": {},
        "unit": {},
        "elapsed_s": None,
    }
    for s, m in (("val", va), ("test", te)):
        if not m.any():
            continue
        res["window"][s] = _metrics(y[m], prob[s].argmax(1), prob[s])
        if args.agg_unit:
            uu, yy, pp, incons = agg_units(units[m], prob[s], y[m])
            res["unit"][s] = {**_metrics(yy, pp.argmax(1), pp),
                              "n_units": int(len(uu)), "inconsistent_units": incons}
    res["elapsed_s"] = round(time.time() - t0, 1)
    res["test_freeze_sha256"] = freeze["test_block_sha256"]
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("window", "unit")}, ensure_ascii=False)[:600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
