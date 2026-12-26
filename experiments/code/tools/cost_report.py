#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cost_report.py — 按 run / 实验汇总开销（T-086，MVE 用）。

读取 `runs/*/meta.json` 与 `runs/*/metrics.json`，输出一张表：
run_id / created_at / arm / smoke / wall_clock_s / predictions / failures /
LLM calls / tokens / budget / stopped_by。

只读；不修改 run。缺失字段显示 `—`，不猜。

用法：
  python3 tools/cost_report.py --runs runs
  python3 tools/cost_report.py --runs runs --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def summarize(run_dir: Path) -> dict:
    meta = load(run_dir / "meta.json")
    metrics = load(run_dir / "metrics.json")
    budget = meta.get("budget", {}) if isinstance(meta.get("budget"), dict) else {}
    harness = meta.get("harness", {}) if isinstance(meta.get("harness"), dict) else {}
    lmetrics = load(run_dir / "l-arm" / "metrics.json")
    fmetrics = load(run_dir / "f-arm" / "metrics.json")
    rmetrics = load(run_dir / "r-arm" / "metrics.json")
    lusage = lmetrics.get("usage_total") if isinstance(lmetrics.get("usage_total"), dict) else {}
    tokens = metrics.get("tokens") if isinstance(metrics.get("tokens"), dict) else {}
    return {
        "run_id": meta.get("run_id") or run_dir.name,
        "created_at": meta.get("created_at"),
        "arm": (meta.get("arm") or {}).get("id") if isinstance(meta.get("arm"), dict) else None,
        "smoke": meta.get("smoke"),
        "wall_clock_s": metrics.get("wall_clock_s"),
        "n_predictions": metrics.get("n_predictions") or lmetrics.get("n") or fmetrics.get("n") or rmetrics.get("n"),
        "n_failures": metrics.get("n_failures"),
        "llm_calls": harness.get("llm_calls") or metrics.get("n_llm_calls") or tokens.get("llm_calls") or lmetrics.get("n_api_calls"),
        "prompt_tokens": harness.get("prompt_tokens") or metrics.get("prompt_tokens") or tokens.get("input_tokens") or lusage.get("input_tokens"),
        "completion_tokens": harness.get("completion_tokens") or metrics.get("completion_tokens") or tokens.get("output_tokens") or lusage.get("output_tokens"),
        "total_tokens": tokens.get("total_tokens") or lusage.get("total_tokens"),
        "budget_wall_min": budget.get("max_wall_clock_min"),
        "budget_tokens": budget.get("max_llm_tokens_total"),
        "stopped_by": meta.get("stopped_by"),
    }


def fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs", help="run 根目录")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    root = Path(args.runs)
    if not root.is_dir():
        print(f"run 目录不存在：{root}", file=sys.stderr)
        return 2

    rows = []
    for d in sorted(root.iterdir()):
        if d.is_dir() and (d / "meta.json").exists():
            rows.append(summarize(d))

    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0

    cols = ["run_id", "created_at", "arm", "smoke", "wall_clock_s", "n_predictions",
            "n_failures", "llm_calls", "prompt_tokens", "completion_tokens", "total_tokens",
            "budget_wall_min", "budget_tokens", "stopped_by"]
    print(" | ".join(cols))
    print("-" * 100)
    for r in rows:
        print(" | ".join(fmt(r.get(c)) for c in cols))
    print(f"\n{len(rows)} run(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
