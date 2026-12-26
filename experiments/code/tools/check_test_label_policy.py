#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_test_label_policy.py — INV-035：测试标签只用于最终评分。

规则（docs/analagent/08-eval.md §8.1.8 / INVARIANTS.md INV-035）：
  - 新 run 的 process.json.labels.used_target 必须为 0；
  - 禁止 e4_used=true / E4 / E3+E4 用于 test/E-test；
  - 历史 E4 run 通过显式白名单只读放行，并打印 WARN。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# 2026-11-17 之前已执行、已登记的 E4 / E3+E4 run（只读历史，不得新增）
HISTORICAL_E4_PREFIXES = (
    "exp046-online-labeled",
    "exp048-feature-bank-retrieval",
    "exp049-combined-e3-e4",
    "exp050-combined-etest",
    "exp051-t12-combined",
    "exp052-seed-vote-improve",
    "exp053-deap-baseline",
    "exp055-workload-baseline",
    "exp057-deap-etest",
    "exp058-cross-task-policy",
)


def is_historical(path: Path) -> bool:
    return any(p in str(path) for p in HISTORICAL_E4_PREFIXES)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    runs = Path(args.runs)
    n = historical = violations = 0
    for p in sorted(runs.rglob("process.json")):
        try:
            proc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if proc.get("schema") != "process/v1":
            continue
        labels = proc.get("labels") or {}
        used_target = labels.get("used_target", 0)
        e4 = bool(labels.get("e4_used")) or "E4" in str(proc.get("arm", ""))
        if not isinstance(used_target, int):
            print(f"FAIL {p}: used_target 不是整数：{used_target!r}")
            violations += 1
            continue
        if used_target > 0 or e4:
            n += 1
            if is_historical(p):
                historical += 1
                if not args.quiet:
                    print(f"WARN historical E4 (retired): {p} used_target={used_target}")
            else:
                print(f"FAIL {p}: used_target={used_target} / e4_used={e4}；INV-035 禁止 E4 用于 test")
                violations += 1
        if labels.get("test_label_policy") not in (None, "scoring_only"):
            print(f"FAIL {p}: test_label_policy={labels.get('test_label_policy')!r}（只允许 scoring_only）")
            violations += 1
        if labels.get("labels_access") not in (None, "scoring_only"):
            print(f"FAIL {p}: labels_access={labels.get('labels_access')!r}（只允许 scoring_only）")
            violations += 1

    print(f"test-label-policy: E4 相关 run {n}；历史放行 {historical}；违规 {violations}")
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
