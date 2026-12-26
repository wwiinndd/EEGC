#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_figures_sync.py — 门禁：改了数字/来源之后，必须重建 `figures/`。

规则（与 `metrics/README.md` §4、`figures/README.md` 规则 8、`docs/analagent/36` §2.1 对应）：
  1. `figures/_build.json` 的 `built_at` 必须**晚于** `metrics/final_numbers.yaml` 的 mtime；
  2. 必须晚于每张图 `source_data` 里列出的**现存文件**的 mtime（run JSON / npz / 数据文件）；
  3. `figures/INDEX.md` 必须不早于 `_build.json`（即 INDEX 是最近一次构建写的）。

只比较「图的数据来源」；笔记/文档改动不触发。若失败：跑 `.venv/bin/python tools/figures_build.py`
然后重试。

用法：`python3 tools/check_figures_sync.py [--figures figures] [--metrics metrics/final_numbers.yaml]`
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", default=str(FIG))
    ap.add_argument("--metrics", default=str(ROOT / "metrics/final_numbers.yaml"))
    args = ap.parse_args(argv)
    fig = Path(args.figures)
    build = json.loads((fig / "_build.json").read_text(encoding="utf-8"))
    built = datetime.fromisoformat(build["built_at"])
    if built.tzinfo is None:
        built = built.replace(tzinfo=timezone.utc)
    built_ts = built.timestamp()
    errs: list[str] = []

    metrics = Path(args.metrics)
    if metrics.is_file() and metrics.stat().st_mtime > built_ts + 1:
        errs.append(f"{metrics.relative_to(ROOT)} 比 figures/_build.json 新"
                    f"（{_iso(metrics.stat().st_mtime)} > {build['built_at']}）→ 先重建图")

    index = fig / "INDEX.md"
    if index.is_file() and index.stat().st_mtime < built_ts - 1:
        errs.append("figures/INDEX.md 早于 _build.json（INDEX 未由最近一次构建写出）")

    checked = 0
    for meta_p in sorted(fig.glob("fig*.json")):
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        for src in meta.get("source_data") or []:
            s = str(src).strip()
            # 只处理形如 runs/... 或 data/... 的路径（散文/协议描述跳过）
            cand = ROOT / s.split("（")[0].strip()
            if not s.startswith(("runs/", "data/")) or not cand.exists():
                continue
            checked += 1
            if cand.stat().st_mtime > built_ts + 1:
                errs.append(f"{meta_p.name} 的来源 {s} 比图新（{_iso(cand.stat().st_mtime)}）")

    if errs:
        print("FAIL: figures/ 与数字来源不同步", file=sys.stderr)
        for e in errs:
            print("  - " + e, file=sys.stderr)
        print("修复：.venv/bin/python tools/figures_build.py", file=sys.stderr)
        return 1
    print(f"PASS: figures 同步（built_at={build['built_at']}，检查 {checked} 个来源文件）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
