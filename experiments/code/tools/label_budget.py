#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""label_budget.py — 标签预算的推断/校验/回填（process/v1 的 labels 块）。

规则（docs/analagent/27-eval-standard.md §3.4）：
  - E2 zero-shot：源域标签用于训练/选择；目标标签 0；
  - E3 F-adapt：源域标签；目标标签 0；transductive_features=true；
  - E4 online：源域标签 + 目标 N 条标签；used_target=N（unit=clip/trial）；
  - 任何条件：selection_used_target/test_used_for_selection 必须为 false。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def infer(proc: dict) -> dict:
    arm = str(proc.get("arm") or "")
    tier = str((proc.get("protocol") or {}).get("tier") or "")
    ev = str(proc.get("evaluator") or "")
    inputs = proc.get("inputs") or {}
    labels = {
        "used_source": True,
        "used_target": 0,
        "used_target_unit": "none",
        "selection_used_target": False,
        "test_used_for_selection": False,
        "transductive_features": False,
        "backfilled": True,
    }
    if arm.startswith("Floor"):
        labels.update({"used_source": False, "note": "地板条件：不训练，标签只用于评分"})
    elif arm == "L":
        labels.update({"used_source": False, "note": "L 无训练；标签只用于评分"})
    elif "E4" in arm or tier.startswith("E4"):
        n = inputs.get("n_grid_clips") or inputs.get("n_grid") or []
        mx = max([int(x) for x in n]) if n else 0
        labels.update({"used_target": mx, "used_target_unit": "clip",
                       "note": "在线有标签：used_target 为该 run 的最大标签预算（逐点见 records）"})
    elif "E3" in arm or tier.startswith("E3") or arm == "F-adapt":
        labels.update({"transductive_features": True,
                       "note": "无标签适应：只用目标被试的无标签特征"})
    elif arm in ("F", "R") or ev.startswith("r_multiclass"):
        labels["note"] = "监督臂：源域标签用于训练/内层选择；目标标签 0"
    return labels


def validate(proc: dict, labels: dict) -> list[str]:
    errs = []
    for k in ("used_source", "used_target", "used_target_unit", "selection_used_target"):
        if k not in labels:
            errs.append(f"缺字段 {k}")
    if labels.get("selection_used_target") is not False:
        errs.append("selection_used_target 必须 false")
    if labels.get("test_used_for_selection") not in (None, False):
        errs.append("test_used_for_selection 必须 false")
    ut = labels.get("used_target")
    if not isinstance(ut, int) or ut < 0:
        errs.append("used_target 必须是 >=0 的整数")
    if isinstance(ut, int) and ut > 0 and labels.get("used_target_unit") in (None, "none"):
        errs.append("used_target>0 时 used_target_unit 不能是 none")
    arm = str(proc.get("arm") or "")
    if arm.startswith("Floor") or arm == "L":
        if labels.get("used_source") is not False:
            errs.append(f"{arm} 的 used_source 必须 false")
    return errs


def iter_process(runs: Path):
    for p in sorted(runs.rglob("process.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("schema") != "process/v1":
            continue
        yield p, d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--write", action="store_true", help="回填缺失/无效的 labels 块")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    runs = Path(args.runs)
    n_total = n_missing = n_bad = n_fixed = 0
    for p, proc in iter_process(runs):
        n_total += 1
        labels = proc.get("labels")
        if labels is None:
            n_missing += 1
            if args.write:
                proc["labels"] = infer(proc)
                p.write_text(json.dumps(proc, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
                n_fixed += 1
            continue
        errs = validate(proc, labels)
        if errs:
            n_bad += 1
            if not args.quiet:
                print(f"FAIL {p}: {'; '.join(errs)}")
            if args.write:
                proc["labels"] = infer(proc)
                p.write_text(json.dumps(proc, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
                n_fixed += 1
    print(f"label-budget: {n_total} process.json；缺失 {n_missing}；无效 {n_bad}；回填 {n_fixed}")
    if n_bad and not args.write:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
