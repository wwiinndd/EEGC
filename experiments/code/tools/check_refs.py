#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_refs.py — 论文引用本地化门禁（2026-11-15 用户定规则）。

规则：论文里**每一条被引用的文献**都必须
  1) 在 `refs/<category>/R-NN__...pdf` 有本地原文；
  2) 在 `docs/analagent/10-citation-ledger.md` 有 R-NN 条目（且条目里出现该文件名/路径）；
  3) 在该论文自己的 `paper/paperN/bib/*.bib` 条目里带 `r-id = {R-NN}` 与 `file = {refs/...pdf}`（或 `local`）。

论文目录约定：`paper/paperN/{en,zh}/`（一篇论文一个编号目录）；**bib 按论文隔离**：
`paper/paperN/bib/*.bib`，只放该论文引用的条目；`refs/` 与台账仍是全项目共享。

本脚本检查：
  A. 引用的 bibkey 是否都在 refs.bib（`\\cite{...}` 与中文 `[引用: key]`）；
  B. 被引条目：r-id/file 是否齐全、PDF 是否存在、ledger 是否有该 R-id；
  C. 反向：`refs/**/*.pdf` 是否都在 ledger 里登记（孤儿 PDF 默认算失败）；
  D. 未被引用的 bib 条目：缺 r-id/file 只警告（模板示例可保留）。

用法：
  python3 tools/check_refs.py                 # 全检查
  python3 tools/check_refs.py --allow-orphans # 允许尚未登记的 PDF（不推荐）
退出码 0 = PASS，1 = FAIL。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIB_GLOB = 'paper/paper*/bib/*.bib'
LEDGER = ROOT / 'docs/analagent/10-citation-ledger.md'
REFS = ROOT / 'refs'
TEX_GLOBS = ['paper/paper*/en/**/*.tex', 'paper/paper*/zh/**/*.tex']


def parse_fields(body: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    pos = 0
    while True:
        m = re.search(r'([A-Za-z][\w-]*)\s*=\s*', body[pos:])
        if not m:
            break
        key = m.group(1).lower()
        k = pos + m.end()
        if k >= len(body):
            break
        if body[k] == '{':
            depth, e = 1, k + 1
            while e < len(body) and depth:
                if body[e] == '{':
                    depth += 1
                elif body[e] == '}':
                    depth -= 1
                e += 1
            val = body[k + 1:e - 1]
            pos = e
        elif body[k] == '"':
            e = body.index('"', k + 1)
            val = body[k + 1:e]
            pos = e + 1
        else:
            m2 = re.match(r'[^,}]+', body[k:])
            val = m2.group(0) if m2 else ''
            pos = k + len(val)
        fields[key] = ' '.join(val.split())
    return fields


def parse_bib(text: str) -> dict[str, dict]:
    entries: dict[str, dict] = {}
    for m in re.finditer(r'@(\w+)\{([^,]+),', text):
        start = m.end()
        depth, j = 1, start
        while j < len(text) and depth:
            if text[j] == '{':
                depth += 1
            elif text[j] == '}':
                depth -= 1
            j += 1
        entries[m.group(2).strip()] = {'type': m.group(1), 'fields': parse_fields(text[start:j - 1])}
    return entries


def cited_keys() -> dict[str, set[str]]:
    used: dict[str, set[str]] = {}
    for pat in TEX_GLOBS:
        for p in ROOT.glob(pat):
            t = p.read_text(encoding='utf-8', errors='ignore')
            # 去掉 LaTeX 注释（未转义的 % 到行尾），避免把模板注释里的占位 key 当真引用
            t = re.sub(r'(?<!\\)%.*', '', t)
            keys: set[str] = set()
            for m in re.finditer(r'\\[a-zA-Z]*cite[a-zA-Z]*\*?(?:\[[^\]]*\])?\{([^}]*)\}', t):
                keys |= {k.strip() for k in m.group(1).split(',') if k.strip()}
            for m in re.finditer(r'\[引用:\s*([^\]]+)\]', t):
                keys |= {k.strip() for k in re.split(r'[,，、\s]+', m.group(1)) if k.strip()}
            if keys:
                used[str(p.relative_to(ROOT))] = keys
    return used


def ledger_text() -> str:
    return LEDGER.read_text(encoding='utf-8') if LEDGER.exists() else ''


def load_bibs() -> dict[str, dict[str, dict]]:
    """paperN -> {key: entry}，按论文隔离。"""
    out: dict[str, dict[str, dict]] = {}
    for p in sorted(ROOT.glob(BIB_GLOB)):
        paper = p.parent.parent.name
        out.setdefault(paper, {}).update(parse_bib(p.read_text(encoding='utf-8')))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--allow-orphans', action='store_true')
    args = ap.parse_args(argv)

    errors: list[str] = []
    warnings: list[str] = []

    bibs = load_bibs()
    if not bibs:
        print(f'FAIL: 没有找到任何论文 bib: {BIB_GLOB}')
        return 1
    led = ledger_text()
    used = cited_keys()

    total = sum(len(e) for e in bibs.values())
    print(f'bib entries: {total}（{len(bibs)} 篇论文）；被引用的 tex: {len(used)}')

    all_cited: set[str] = set()
    for texfile, keys in sorted(used.items()):
        m = re.match(r'paper/(paper\d+)/', texfile)
        paper = m.group(1) if m else ''
        entries = bibs.get(paper, {})
        missing_bib = sorted(k for k in keys if k not in entries)
        if missing_bib:
            errors.append(f'{texfile}: {paper}/bib 里不存在的 key: {missing_bib}')
        all_cited |= keys
        print(f'  {texfile}: {len(keys)} keys（{paper}/bib）')

    for key in sorted(all_cited):
        m0 = None
        for texfile, keys in used.items():
            if key in keys:
                m0 = re.match(r'paper/(paper\d+)/', texfile)
                break
        paper = m0.group(1) if m0 else ''
        ent = bibs.get(paper, {}).get(key)
        if ent is None:
            continue
        f = ent['fields']
        r_id = f.get('r-id') or f.get('r_id') or f.get('rid') or ''
        file = f.get('file') or f.get('local') or ''
        m = re.search(r'R-\d+', r_id)
        if not m:
            errors.append(f'{paper}/bib[{key}]: 缺 r-id 字段（应为 R-NN）')
            continue
        rid = m.group(0)
        if not file:
            errors.append(f'{paper}/bib[{key}]: 缺 file 字段（指向 refs/ 下 PDF）')
            continue
        p = Path(file)
        p = p if p.is_absolute() else ROOT / p
        if not str(file).startswith('refs/'):
            errors.append(f'{paper}/bib[{key}]: file 必须指向 refs/ 下的原文: {file}')
        if rid not in Path(file).name:
            errors.append(f'{paper}/bib[{key}]: file 文件名不含 {rid}: {file}')
        if not p.exists():
            errors.append(f'{paper}/bib[{key}]: file 不存在: {file}')
        if rid not in led:
            errors.append(f'{paper}/bib[{key}]: ledger 中没有 {rid}')
        elif file.split('/')[-1] not in led and file not in led:
            warnings.append(f'{paper}/bib[{key}]: ledger 里没直接出现文件名 {Path(file).name}（有 {rid} 即可，建议补链接）')

    # orphans: refs/ 下 PDF 是否都在 ledger
    for pdf in sorted(REFS.rglob('*.pdf')):
        rid = re.search(r'R-\d+', pdf.name)
        rel = str(pdf.relative_to(ROOT))
        if not rid:
            errors.append(f'refs 文件名缺 R-NN 前缀: {rel}')
        elif rid.group(0) not in led:
            (warnings if args.allow_orphans else errors).append(
                f'refs PDF 未在 ledger 登记: {rel}（{rid.group(0)}）')

    # uncited entries: warning only
    for paper, entries in bibs.items():
        for key, ent in entries.items():
            if key in all_cited:
                continue
            f = ent['fields']
            if not (f.get('r-id') or f.get('file') or f.get('local')):
                warnings.append(f'{paper}/bib[{key}]: 未被引用且缺 r-id/file（模板条目可保留，引用前必须补齐）')

    if warnings:
        print('\nWARN:')
        for w in warnings:
            print('  -', w)
    if errors:
        print('\nFAIL:')
        for e in errors:
            print('  -', e)
        print(f'\n合计 {len(errors)} 个错误。规则见 docs/analagent/10-citation-ledger.md §2.6')
        return 1
    print('\nPASS: 所有被引文献都有本地原文 + ledger 登记 + bib 字段。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
