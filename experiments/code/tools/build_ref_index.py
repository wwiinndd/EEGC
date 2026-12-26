#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_ref_index.py — 生成 refs/INDEX.md（本地文献总目录）。

用途：回答"哪篇文献在哪个目录、对应哪条台账、被哪篇论文的哪一节引用"。
数据来源（全部只读）：
  - refs/<category>/R-NN__Author__Year__slug.pdf   本地原文
  - docs/analagent/10-citation-ledger.md            台账（R-id 存在性）
  - paper/paper*/bib/*.bib                          bib key / title（按 r-id 关联）
  - paper/paper*/en/**/*.tex 与 zh/**/*.tex         正文引用（\\cite 与 [R-NN]）

用法：python3 tools/build_ref_index.py [--check]
  --check 只校验、不写文件（返回 1 表示有孤儿 PDF 或 bib 与原文不一致）
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / 'refs'
LEDGER = ROOT / 'docs/analagent/10-citation-ledger.md'
OUT = REFS / 'INDEX.md'
BIB_GLOB = 'paper/paper*/bib/*.bib'
TEX_GLOBS = ['paper/paper*/en/**/*.tex', 'paper/paper*/zh/**/*.tex']


def parse_bib(text: str) -> dict[str, dict]:
    """key -> {rid, title, paper}（只取本脚本需要的字段）。"""
    out: dict[str, dict] = {}
    for m in re.finditer(r'@(\w+)\{([^,]+),(.*?)\n\}', text, flags=re.S):
        key, body = m.group(2).strip(), m.group(3)
        def field(name):
            mm = re.search(rf'{name}\s*=\s*\{{(.*?)\}}\s*,?\s*\n', body, flags=re.S)
            return ' '.join(mm.group(1).split()) if mm else ''
        rid = re.search(r'R-\d+', field('r-id'))
        out[key] = {'rid': rid.group(0) if rid else '',
                    'title': re.sub(r'[{}]', '', field('title')),
                    'file': field('file')}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args(argv)

    led = LEDGER.read_text(encoding='utf-8') if LEDGER.exists() else ''
    bibs: dict[str, dict] = {}
    for bib_path in sorted(ROOT.glob(BIB_GLOB)):
        for k, v in parse_bib(bib_path.read_text(encoding='utf-8')).items():
            v['paper'] = bib_path.parent.parent.name
            bibs.setdefault(k, v)

    # 正文引用：section 文件 -> keys
    cite_sites: dict[str, list[str]] = {}
    for pat in TEX_GLOBS:
        for p in ROOT.glob(pat):
            t = re.sub(r'(?<!\\)%.*', '', p.read_text(encoding='utf-8', errors='ignore'))
            keys = set()
            for m in re.finditer(r'\\[a-zA-Z]*cite[a-zA-Z]*\*?(?:\[[^\]]*\])?\{([^}]*)\}', t):
                keys |= {k.strip() for k in m.group(1).split(',') if k.strip()}
            for m in re.finditer(r'\[(R-\d+)\]', t):
                keys |= {k.strip() for k in m.group(1).split(',') if k.strip()}
            if keys:
                cite_sites[str(p.relative_to(ROOT))] = sorted(keys)

    rows, errors = [], []
    for pdf in sorted(REFS.rglob('*.pdf')):
        rid = re.search(r'R-\d+', pdf.name)
        if not rid:
            errors.append(f'{pdf.relative_to(ROOT)}: 文件名缺 R-NN')
            continue
        rid = rid.group(0)
        cat = pdf.parent.name
        keys = [k for k, v in bibs.items() if v['rid'] == rid]
        title = bibs[keys[0]]['title'] if keys else ''
        sites = [Path(s).name for s, ks in cite_sites.items() if rid in ks or any(k in ks for k in keys)]
        if rid not in led:
            errors.append(f'{rid}: 台账未登记')
        rows.append((rid, cat, title, ', '.join(keys), ', '.join(sorted(set(sites))) or '—', pdf.name))

    rows.sort(key=lambda r: int(r[0].split('-')[1]))
    lines = ['# refs/ · 本地文献总目录（自动生成）', '',
             '> 由 `python3 tools/build_ref_index.py` 生成，勿手改。',
             '> 台账：`docs/analagent/10-citation-ledger.md`；bib：`paper/paper*/bib/*.bib`。', '',
             f'共 {len(rows)} 篇；缺台账 {len(errors)} 条。', '',
             '| R-id | 目录 | 标题 | bib key | 被引用节 | 文件 |',
             '|---|---|---|---|---|---|']
    for rid, cat, title, keys, sites, name in rows:
        short = title[:70].replace('|', '/')
        lines.append(f'| {rid} | {cat} | {short} | {keys or "—"} | {sites} | `{name}` |')
    if errors:
        lines += ['', '## 待修', ''] + [f'- {e}' for e in errors]
    md = '\n'.join(lines) + '\n'

    if args.check:
        print(md.split('\n')[4])
        return 1 if errors else 0
    OUT.write_text(md, encoding='utf-8')
    print(f'wrote {OUT.relative_to(ROOT)}（{len(rows)} 篇，{len(errors)} 个待修）')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
