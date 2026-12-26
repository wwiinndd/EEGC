#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cost_live.py — 读取 L 的 live_usage.jsonl / metrics.json，估算调用与费用。

价格来源：DeepSeek 官方 pricing（2026-11-05 抓取）：
  https://api-docs.deepseek.com/quick_start/pricing/
deepseek-flash, USD / 1M tokens:
  cache hit:  peak 0.006, off-peak 0.003
  cache miss: peak 0.3,   off-peak 0.15
  output:     peak 1.2,   off-peak 0.6
Peak: UTC 01:00-04:00 / 06:00-10:00, Mon-Fri (Asia/Shanghai 09:00-12:00 / 14:00-18:00), excl. CN holidays.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

PRICES = {
    "peak": {"hit": 0.006, "miss": 0.3, "output": 1.2},
    "offpeak": {"hit": 0.003, "miss": 0.15, "output": 0.6},
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--l-dir", help="指定 run 下的 L 臂子目录")
    pricing = ap.add_mutually_exclusive_group()
    pricing.add_argument("--pricing", choices=("offpeak", "peak", "auto"), default="offpeak")
    pricing.add_argument("--peak", dest="pricing", action="store_const", const="peak", help="按 peak 价；默认 off-peak")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.run)
    l_dir = root / (args.l_dir or "l-arm")
    if args.l_dir:
        if Path(args.l_dir).is_absolute() or ".." in Path(args.l_dir).parts:
            ap.error("--l-dir 必须是 run 下的相对路径")
    elif root.is_dir():
        candidates = [
            d / "live_usage.jsonl" for d in root.iterdir()
            if d.is_dir() and (d.name == "l-arm" or d.name.startswith("l-arm-"))
            and (d / "live_usage.jsonl").is_file()
            and (d / "live_usage.jsonl").read_text(encoding="utf-8").strip()
        ]
        if candidates:
            l_dir = max(candidates, key=lambda p: p.stat().st_mtime_ns).parent
    live = l_dir / "live_usage.jsonl"
    if not live.is_file() and not args.l_dir:
        live = root / "live_usage.jsonl"
    metrics = {}
    mpath = l_dir / "metrics.json"
    if not mpath.is_file() and not args.l_dir:
        mpath = root / "metrics.json"
    if mpath.is_file():
        metrics = json.loads(mpath.read_text(encoding="utf-8"))
    if live.is_file() and live.read_text(encoding="utf-8").strip():
        lines = live.read_text(encoding="utf-8").strip().splitlines()
        last = json.loads(lines[-1])
        cum = last["cumulative"]
        calls = cum["calls"]; inp = cum["input_tokens"]; out = cum["output_tokens"]
        hit = cum["cache_read_tokens"]; wall = last["elapsed_s"]
        source = str(live)
    else:
        if args.pricing == "auto":
            ap.error("--pricing auto 需要非空 live_usage.jsonl 中的逐次调用时间")
        u = metrics.get("usage_total") or {}
        calls = metrics.get("n_api_calls") or 0
        inp = u.get("input_tokens", 0); out = u.get("output_tokens", 0); hit = u.get("cache_read_tokens", 0)
        wall = metrics.get("wall_clock_s"); source = str(mpath)
    miss = max(0, inp - hit)
    p = PRICES["peak" if args.pricing == "peak" else "offpeak"]
    cost = (hit / 1e6) * p["hit"] + (miss / 1e6) * p["miss"] + (out / 1e6) * p["output"]
    mixed_note = None
    if args.pricing == "auto":
        # 时间基准：插件 run 有 meta.created_at（UTC）；手工 run 的目录名时间戳是本地
        # Asia/Shanghai 时间（由 shell `date` 生成）。不能统一按 UTC 解析，否则手工 run
        # 会被算成错误时段。
        start = None
        meta_path = root / "meta.json"
        if meta_path.is_file():
            try:
                created = json.loads(meta_path.read_text(encoding="utf-8")).get("created_at")
                if created:
                    start = datetime.fromisoformat(created.replace("Z", "+00:00")).astimezone(timezone.utc)
            except ValueError:
                start = None
        if start is None:
            # 手工 run 的目录名时间戳是本地时间；嵌套布局（如 <run>/t1-200）向上找带时间戳的祖先。
            import re as _re
            node = root
            while True:
                m = _re.search(r"(\d{8}-\d{6})(?:-[0-9A-Za-z]+)?$", node.name)
                if m:
                    try:
                        start = (datetime.strptime(m.group(1), "%Y%m%d-%H%M%S")
                                 .replace(tzinfo=ZoneInfo("Asia/Shanghai")).astimezone(timezone.utc))
                        break
                    except ValueError:
                        pass
                if node.parent == node:
                    break
                node = node.parent
            if start is None:
                ap.error("--pricing auto 需要 meta.created_at 或 path 中含 YYYYMMDD-HHMMSS 时间戳")
        shanghai = ZoneInfo("Asia/Shanghai")
        cost = 0.0
        peak_calls = 0
        for line in lines:
            row = json.loads(line)
            when = (start + timedelta(seconds=row["elapsed_s"])).astimezone(shanghai)
            is_peak = when.weekday() < 5 and (9 <= when.hour < 12 or 14 <= when.hour < 18)
            peak_calls += int(is_peak)
            p = PRICES["peak" if is_peak else "offpeak"]
            u = row["usage"]
            row_inp = u.get("prompt_tokens", 0)
            row_out = u.get("completion_tokens", 0)
            row_hit = u.get("prompt_cache_hit_tokens", (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            row_miss = max(0, row_inp - row_hit)
            cost += (row_hit / 1e6) * p["hit"] + (row_miss / 1e6) * p["miss"] + (row_out / 1e6) * p["output"]
        mixed_note = f"{peak_calls}/{len(lines)} 次调用按 peak 计价（Asia/Shanghai，忽略法定节假日）"
    res = {
        "run": str(root), "source": source,
        "pricing": args.pricing,
        "calls": calls, "input_tokens": inp, "cache_read_tokens": hit,
        "cache_miss_tokens": miss, "output_tokens": out,
        "total_tokens": inp + out, "wall_clock_s": wall,
        "estimated_usd": cost,
        "note": "estimate only; provider pricing may change",
        "l_dir": str(Path(source).parent.relative_to(root)),
        "cost_mixed_note": mixed_note,
    }
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f"run={root} pricing={res['pricing']} l_dir={res['l_dir']}")
        print(f"calls={calls} wall={wall if wall is not None else '—'}s")
        print(f"input={inp} (cache hit {hit} / miss {miss}) output={out} total={inp+out}")
        print(f"estimated cost = ${cost:.6f} ({res['pricing']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
