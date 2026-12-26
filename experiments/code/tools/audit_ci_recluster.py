#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audit_ci_recluster.py — 用逐 trial 预测重算「被试/患者聚类」的 95% CI。

为什么需要：2026-11-14 的一批 one-shot run 的 CI 用了错误的 resample 单位
（BCIC 抽 trial、Zyma 转导抽窗、TUAB 抽 recording 而非患者）。`12-metrics.md` §3
要求**整组抽分组键**（被试/患者），§6quinquies.5 要求 G<20 时声明「聚类数不足」。

本脚本只做重算，不做判定；输出每组数、点估计、聚类 bootstrap 区间、以及是否满足
`G ≥ 20` 的声明条件。

用法：
  python3 tools/audit_ci_recluster.py --pred runs/audit-replay-20261117/zyma/predictions/train00-25
  python3 tools/audit_ci_recluster.py --pred-file <predictions.jsonl> --seed 20261114 --n 10000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def read_rows(path: Path):
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def ba(y, p, classes):
    rec = []
    for c in classes:
        m = y == c
        if m.sum() == 0:
            continue
        rec.append(float((p[m] == c).mean()))
    return float(np.mean(rec)) if rec else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", help="arm 目录（含 predictions.jsonl）")
    ap.add_argument("--pred-file", help="直接给 predictions.jsonl")
    ap.add_argument("--group", default="subject_id", help="分组键字段名（默认 subject_id）")
    ap.add_argument("--seed", type=int, default=20261114)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    path = Path(args.pred) / "predictions.jsonl" if args.pred else Path(args.pred_file)
    rows = read_rows(path)
    y = np.array([r["y_true"] for r in rows])
    p = np.array([r["y_pred"] for r in rows])
    g = np.array([str(r[args.group]) for r in rows])
    classes = sorted(set(y.tolist()))
    groups = sorted(set(g.tolist()))

    point = ba(y, p, classes)
    rng = np.random.RandomState(args.seed)
    boots = []
    for _ in range(args.n):
        pick = rng.choice(len(groups), len(groups), replace=True)
        idx = np.concatenate([np.where(g == groups[k])[0] for k in pick])
        if len(set(y[idx].tolist())) < len(classes):
            continue
        boots.append(ba(y[idx], p[idx], classes))
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else None

    per_group = {}
    for gg in groups:
        m = g == gg
        per_group[gg] = {"n": int(m.sum()), "ba": ba(y[m], p[m], classes)}

    out = {
        "pred": str(path), "group": args.group,
        "n_trials": int(len(y)), "n_classes": len(classes),
        "n_clusters": len(groups),
        "point_ba": point,
        "clustered_bootstrap_ci95": ci,
        "n_boot_valid": len(boots),
        "method": f"cluster bootstrap over {args.group} (B={args.n}, seed={args.seed}, 整组抽)",
        "clusters_ge_20": len(groups) >= 20,
        "per_group": per_group,
    }
    if args.json:
        print(json.dumps(out, indent=1, ensure_ascii=False))
    else:
        print(f"{path}")
        print(f"  {args.group}: {len(groups)} 组 · n={len(y)} · BA={point:.4f}")
        if ci:
            print(f"  聚类 bootstrap CI95 = [{ci[0]:.4f}, {ci[1]:.4f}]（B={len(boots)}, seed={args.seed}）")
        else:
            print("  CI 不可计算（bootstrap 全部退化）")
        print(f"  G≥20? {'是' if len(groups) >= 20 else '否 —— 必须声明「聚类数不足」（12 §6quinquies.5）'}")
        for k, v in per_group.items():
            print(f"    {k}: n={v['n']:>6d} BA={v['ba']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
