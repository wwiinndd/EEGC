#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_translation_parity.py — 中英周报「逐段对照」校验。

规则：docs/analagent/23-weekly-report-spec.md §4.5。
做法：按段落切分（排除标题、表格、图片、引用块、参考文献行），比较两边的段落数与逐段首句。

用法：
  python3 tools/check_translation_parity.py 261118/Weeklyrepo261118-zh.md 261118/Weeklyrepo261118-en.md
  ... --verbose   # 同时打印每段首句，便于人工对照

退出码：0 = 段落数一致；1 = 不一致（或文件不存在）。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SKIP_PREFIX = ('#', '|', '!', '>', '[', 'To-do', 'References', '参考文献', 'Summary',
               'Current Specific Tasks:', 'General description:', 'Rationale:')
SKIP_EXACT = {'Done.', 'To-do list:', 'To-do-list:'}


def paragraphs(path: Path) -> list[str]:
    out: list[str] = []
    for raw in path.read_text(encoding='utf-8').splitlines():
        p = raw.strip()
        if not p or p in SKIP_EXACT:
            continue
        if p.startswith(SKIP_PREFIX):
            continue
        p = re.sub(r'\*\*|\*|<u>|</u>', '', p)
        out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('zh')
    ap.add_argument('en')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()

    zh_path, en_path = Path(a.zh), Path(a.en)
    for p in (zh_path, en_path):
        if not p.exists():
            print(f'FAIL: 文件不存在: {p}')
            return 1

    zh, en = paragraphs(zh_path), paragraphs(en_path)
    print(f'zh paragraphs: {len(zh)} | en paragraphs: {len(en)}')

    if len(zh) == len(en):
        print('PASS: 段落数一致')
        if a.verbose:
            for i, (z, e) in enumerate(zip(zh, en), 1):
                print(f'{i:02d} zh: {z[:40]}')
                print(f'   en: {e[:40]}')
        return 0

    print('FAIL: 段落数不一致')
    n = max(len(zh), len(en))
    for i in range(n):
        z = zh[i][:36] if i < len(zh) else '<missing>'
        e = en[i][:36] if i < len(en) else '<missing>'
        flag = '' if (i < len(zh) and i < len(en)) else '  <-- missing'
        print(f'{i+1:02d} | {z} || {e}{flag}')
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
