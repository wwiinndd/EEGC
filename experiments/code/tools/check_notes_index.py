#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_notes_index.py — 确保 notes/ 下每份笔记都在 notes/INDEX.md 登记

用法：
    python3 tools/check_notes_index.py --notes-dir notes --index notes/INDEX.md
退出码：0 = 全部登记；1 = 有遗漏；2 = 输入错误。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="检查 notes/INDEX.md 是否覆盖全部笔记")
    ap.add_argument("--notes-dir", default="notes")
    ap.add_argument("--index", default="notes/INDEX.md")
    args = ap.parse_args(argv)

    notes = Path(args.notes_dir)
    index = Path(args.index)
    if not notes.is_dir():
        print(f"输入错误：{notes} 不是目录", file=sys.stderr)
        return 2
    if not index.is_file():
        print(f"输入错误：{index} 不存在", file=sys.stderr)
        return 2

    text = index.read_text(encoding="utf-8")
    files = sorted(p.name for p in notes.glob("*.md") if p.name != index.name)
    missing = [name for name in files if name not in text]

    for name in files:
        print(f"[{'OK' if name not in missing else 'MISSING'}] {name}")
    if missing:
        print(f"SUMMARY: FAIL — {len(missing)} 份笔记未登记：{', '.join(missing)}")
        return 1
    print(f"SUMMARY: PASS — {len(files)} 份笔记全部登记")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
