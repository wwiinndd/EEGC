#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_runs_index.py — `runs/INDEX.md` 与 `runs/` 目录的一致性门禁（纯标准库）。

规则
----
1. `runs/` 下每个子目录（run_id）必须在 `runs/INDEX.md` 的登记表里出现一行；
2. 表里的每个 run_id 必须对应一个真实存在的目录（删目录要同步删行/改状态）；
3. 登记表每行的状态必须属于词典：`done` / `pilot` / `aux` / `superseded` / `void`
   （允许写作 `` `done` + `void(l-arm)` `` 这类“主状态 + 子目录注记”）。

用法
----
    python3 tools/check_runs_index.py [--runs runs] [--index runs/INDEX.md]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

STATUSES = {"done", "pilot", "aux", "superseded", "void"}
CELL_RUN = re.compile(r"^`([^`]+)`$")
CELL_EXP = re.compile(r"^`([^`]+)`$")


def parse_index(path: Path) -> list[dict]:
    """登记表列序：| # | run_id | 实验 | 标题 | 简要描述 | 状态 | 关键结果 | 体积 |"""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 8 or not cells[0].isdigit():
            continue
        run_m, exp_m = CELL_RUN.match(cells[1]), CELL_EXP.match(cells[2])
        if not run_m or not exp_m:
            continue
        rows.append({"n": int(cells[0]), "run": run_m.group(1), "exp": exp_m.group(1),
                     "status_raw": cells[5]})
    return rows


def status_ok(raw: str) -> bool:
    tokens = re.findall(r"`?([a-z]+)`?", raw.lower())
    found = [t for t in tokens if t in STATUSES]
    return bool(found)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--index", default="runs/INDEX.md")
    args = ap.parse_args(argv)

    runs_dir = Path(args.runs)
    index_path = Path(args.index)
    if not index_path.is_file():
        print(f"FAIL: 缺登记表 {index_path}", file=sys.stderr)
        return 2
    dirs = sorted(p.name for p in runs_dir.iterdir() if p.is_dir())
    rows = parse_index(index_path)

    errors: list[str] = []
    seen = [r["run"] for r in rows]
    if len(set(seen)) != len(seen):
        dup = sorted({x for x in seen if seen.count(x) > 1})
        errors.append(f"登记表有重复 run_id：{dup}")
    for d in dirs:
        if d not in seen:
            errors.append(f"runs/{d} 未在 {index_path} 登记")
    for r in rows:
        if r["run"] not in dirs:
            errors.append(f"登记表第 {r['n']} 行 {r['run']} 在 runs/ 下不存在")
        if not status_ok(r["status_raw"]):
            errors.append(f"登记表第 {r['n']} 行状态非法：{r['status_raw']!r}")
        if not re.fullmatch(r"EXP-\d{3}|TODO-\d{3}|—", r["exp"]):
            errors.append(f"登记表第 {r['n']} 行 EXP 字段非法：{r['exp']!r}")

    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print(f"PASS: {len(dirs)} 个 run 目录全部登记；{len(rows)} 行状态合法")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
