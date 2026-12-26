#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_tool_mode.py — 实验 run 的工具呈现模式审计（PTC / native）

依据
----
- docs/analagent/04-orchestration.md §3.1.2：实验 run 必须 native
- docs/analagent/03-trace.md §4：transcript 来自 --json 的 tool_call/tool_result
- docs/analagent/07-sandbox.md §3.4：未授权工具不可见

为什么需要本检查（2026-10-21 实测）
----------------------------------
DSH 的 PTC 模式（run_code）把 N 次工具调用包在 1 个程序里。会话日志里有
tool/ptc-dispatch 子事件，但 dsh headless 的 --json 事件流**只投影**
tool/call 与 tool/result（外层），不含 PTC 子调用。于是 ANALAgent 从 --json
重建的 transcript 会丢失全部内层工具调用，过程层指标（tool_calls / 参数正确率 /
工具选择）直接失真。

本脚本的判据：一份被测 run 的 session 日志里
  - 不得出现 tool/ptc-dispatch 或 tool/ptc-dispatch-start；
  - 不得出现名为 run_code 的 tool/call。
任一出现即 FAIL（exit 1）。输入不可读/无事件即输入错误（exit 2）。

用法
----
    python3 tools/check_tool_mode.py runs/<run_id>/sessions/*.jsonl.zstd
    python3 tools/check_tool_mode.py runs/<run_id>/          # 目录：递归找 session.v4.jsonl*
    python3 tools/check_tool_mode.py --json <path>          # 机器可读

退出码：0 = PASS（native）；1 = FAIL（发现 PTC）；2 = 输入错误。
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

PTC_EVENT_TYPES = ("tool/ptc-dispatch", "tool/ptc-dispatch-start")
PTC_OUTER_TOOL = "run_code"


def _iter_lines(path: Path):
    """读取 .jsonl 或 .jsonl.zstd（有 zstd 用二进制解压；否则明确报错）。"""
    suffixes = "".join(path.suffixes)
    if suffixes.endswith(".zstd") or suffixes.endswith(".zst"):
        zstd = shutil.which("zstd")
        if zstd is None:
            raise OSError(f"{path}: 需要 zstd 命令解压，但 PATH 中找不到")
        proc = subprocess.Popen([zstd, "-dc", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        for raw in proc.stdout:
            yield raw.decode("utf-8", errors="replace")
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        code = proc.wait()
        if code != 0:
            raise OSError(f"{path}: zstd -dc 退出码 {code}: {err.strip()}")
    else:
        with open(path, encoding="utf-8", errors="replace") as fh:
            yield from fh


def scan(path: Path) -> dict:
    ptc_events = 0
    run_code_calls = 0
    tool_calls = 0
    events = 0
    for line in _iter_lines(path):
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        events += 1
        etype = event.get("type")
        data = event.get("data") if isinstance(event.get("data"), dict) else {}
        if etype in PTC_EVENT_TYPES:
            ptc_events += 1
        elif etype == "tool/call":
            tool_calls += 1
            if data.get("name") == PTC_OUTER_TOOL:
                run_code_calls += 1
    return {
        "path": str(path),
        "events": events,
        "tool_calls": tool_calls,
        "ptc_dispatch_events": ptc_events,
        "run_code_calls": run_code_calls,
        "mode": "ptc" if (ptc_events or run_code_calls) else "native",
        "pass": not (ptc_events or run_code_calls),
    }


def collect(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            out.extend(sorted(p.rglob("session.v4.jsonl*")))
            out.extend(sorted(p.rglob("*.jsonl.zstd")))
            out.extend(sorted(p.rglob("session*.jsonl")))
        elif p.is_file():
            out.append(p)
        else:
            raise OSError(f"不存在：{raw}")
    # 去重且保持顺序
    seen: set[str] = set()
    unique = []
    for p in out:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="审计 run 的工具呈现模式（native / PTC）")
    ap.add_argument("paths", nargs="+", help="session 日志文件或 run 目录")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args(argv)

    try:
        files = collect(args.paths)
    except OSError as exc:
        print(f"输入错误：{exc}", file=sys.stderr)
        return 2
    if not files:
        print("输入错误：没有找到 session.v4.jsonl* 文件", file=sys.stderr)
        return 2

    results = []
    for path in files:
        try:
            results.append(scan(path))
        except OSError as exc:
            print(f"输入错误：{exc}", file=sys.stderr)
            return 2

    failed = [r for r in results if not r["pass"]]
    if args.json:
        print(json.dumps({"pass": not failed, "results": results}, ensure_ascii=False, indent=1))
    else:
        for r in results:
            verdict = "PASS" if r["pass"] else "FAIL"
            print(f"[{verdict}] {r['path']}  mode={r['mode']}  "
                  f"tool_calls={r['tool_calls']}  ptc_dispatch={r['ptc_dispatch_events']}  "
                  f"run_code={r['run_code_calls']}  events={r['events']}")
        print("SUMMARY:", "PASS (native)" if not failed else f"FAIL — {len(failed)} 个会话使用了 PTC / run_code")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
