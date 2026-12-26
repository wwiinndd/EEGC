#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""audit_replay_compare.py — 比对「回放结果 JSON」与「登记结果 JSON」的每个数值。

用途：证明事后确定性回放**没有改变任何数字**（这是把回放当作证据的前提）。
只比数值与键结构；`elapsed_s` 之类计时字段排除。

用法：
  python3 tools/audit_replay_compare.py --original runs/exp175-.../tuab_test.json \
      --replay runs/audit-replay-20261117/tuab/tuab_test.json [--write-diff]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SKIP_KEYS = {"elapsed_s", "created_at", "replay_dir", "original_run"}


def walk(a, b, path="", out=None):
    out = out if out is not None else []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in SKIP_KEYS:
                continue
            if k not in a or k not in b:
                out.append((f"{path}/{k}", "MISSING", None, None))
            else:
                walk(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, f"LEN {len(a)}≠{len(b)}", None, None))
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            out.append((path, "BOOL", a, b))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d = abs(float(a) - float(b))
        out.append((path, "NUM", float(a), float(b), d))
    else:
        if a != b:
            out.append((path, "STR", a, b))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--tol", type=float, default=0.0, help="数值容许误差（默认 0 = 逐位）")
    ap.add_argument("--write-diff", action="store_true", help="在 replay 目录写 aggregate_diff.json")
    args = ap.parse_args(argv)

    o = json.loads(Path(args.original).read_text(encoding="utf-8"))
    r = json.loads(Path(args.replay).read_text(encoding="utf-8"))
    rows = walk(o, r)
    nums = [x for x in rows if x[1] == "NUM"]
    bad = [x for x in rows if x[1] != "NUM" or (x[4] or 0.0) > args.tol]
    maxd = max((x[4] for x in nums), default=0.0)
    print(f"数值字段 {len(nums)} 个 · 最大绝对差 {maxd:.3e} · 不一致 {len(bad)} 个")
    for x in bad[:20]:
        print("  ", x)
    if not bad and nums:
        print("PASS: 回放与登记结果逐位一致（所有数值字段）"
              if args.tol == 0 else f"PASS: 全部在 tol={args.tol} 内")
    if args.write_diff:
        diff = {
            "schema": "audit_replay_diff/v1",
            "original": str(args.original),
            "replay": str(args.replay),
            "n_numeric_fields": len(nums),
            "max_abs_diff": maxd,
            "tol": args.tol,
            "mismatches": [{"path": x[0], "kind": x[1], "a": x[2], "b": x[3]} for x in bad],
            "verdict": "identical" if not bad else "differs",
        }
        dst = Path(args.replay).parent / "aggregate_diff.json"
        dst.write_text(json.dumps(diff, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", dst)
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
