#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_decode_plan.py — 测试辅助：从 selection report 生成合法 decode_plan。

**不是 agent 选择器**：它只按 rank 机械投影，用于跑通 F 执行器/测试。
真正的 F arm 由 agent 读 report 后写 decode_plan；主实验不应使用本工具替 agent 做选择。
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection-report", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--primitives-commit", default="0" * 40)
    ap.add_argument("--rationale", default="test helper: rank 1 projection; not an agent decision")
    args = ap.parse_args(argv)

    report_path = Path(args.selection_report)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    cand = next((c for c in report["candidates"] if c.get("rank") == args.rank), None)
    if cand is None:
        raise SystemExit(f"没有 rank={args.rank} 的候选")
    if not cand.get("valid"):
        raise SystemExit(f"rank={args.rank} 的候选无效")
    plan = {
        "schema": "decode_plan/v1",
        "arm": {
            "id": "F",
            "decision_rule_source": "frozen_primitives",
            "primitives_commit": args.primitives_commit,
        },
        "round": 1,
        "fold": report["outer_fold"],
        "selected_on": "inner_fold",
        "candidate_space": {
            "n_plans": report["candidate_space"]["n_plans"],
            "hash": report["candidate_space"]["hash"],
        },
        "steps": cand["steps"],
        "selection": {
            "criterion": "mean_inner_balanced_accuracy",
            "selection_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
            "selection_mode": "precomputed_report",
            "selection_tool_calls": 0,
            "chosen_rank": args.rank,
        },
        "rationale": args.rationale,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}: fold={plan['fold']} rank={args.rank} plan={cand['plan_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
