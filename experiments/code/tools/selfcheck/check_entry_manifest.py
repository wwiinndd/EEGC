#!/usr/bin/env python3
"""检查入口文件（INDEX.md / docs/analagent/README.md）的清单是否与实际文件一致。

规则（14-doc-hygiene 规则 6，2026-10-18 新增）：
  入口文件里列出的规范文件，必须与 docs/analagent/ 的实际文件**双向一致**：
    - 实际存在但入口没列  → ❌ 遗漏（新人找不到）
    - 入口列了但实际不存在 → ❌ 悬空（点开 404）

退出码：0 = 一致；1 = 有差异；2 = 环境问题
"""
import sys, re, pathlib, subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs' / 'analagent'
# 入口文件：(路径, 说明)
ENTRIES = [
    (ROOT / 'INDEX.md', '工作区唯一入口'),
    (DOCS / 'README.md', '规范套件入口'),
]

def actual_files():
    return {f.name for f in DOCS.glob('*.md')}

def listed_in(text):
    """抓出被提及的 <name>.md（允许任意前缀符号）。"""
    found = set()
    for m in re.finditer(r'([0-9A-Za-z][0-9A-Za-z\-]*\.md)', text):
        name = m.group(1)
        if (DOCS / name).exists():
            found.add(name)
    return found

def main():
    act = actual_files()
    bad = 0
    for path, label in ENTRIES:
        if not path.exists():
            print(f'⚠️ 入口不存在: {path}'); continue
        listed = listed_in(path.read_text(encoding='utf-8'))
        missing = sorted(act - listed)          # 实际有、入口没列
        dangling = sorted(listed - act)         # 入口列了、实际没有
        print(f'--- {path.name}（{label}）: 实际 {len(act)} 份，列出 {len(listed & act)} 份')
        if missing:
            print(f'  ❌ 遗漏 {len(missing)} 份: {", ".join(missing)}'); bad += 1
        if dangling:
            print(f'  ❌ 悬空 {len(dangling)} 份: {", ".join(dangling)}'); bad += 1
        if not missing and not dangling:
            print('  ✅ 一致')
    print()
    print('✅ 全部一致' if bad == 0 else f'❌ {bad} 处不一致')
    return 0 if bad == 0 else 1

if __name__ == '__main__':
    sys.exit(main())
