#!/usr/bin/env python3
"""检查「最后更新」是否与 git 实际改动一致。

判据（14-doc-hygiene 规则 1 + 规则 5）：
  内容变了 → 日期必须更新（规则 1：完成即更新）
  内容没变 → 日期不得改（规则 5：不得为显新鲜而改）

退出码：0 = 全部一致；1 = 有不一致；2 = 环境问题（无 git）
"""
import subprocess, sys, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs' / 'analagent'
DATE_RE = re.compile(r'最后更新：\s*\**\s*(\d{4}-\d{2}-\d{2})')

def git_date(path):
    try:
        out = subprocess.run(
            ['git', 'log', '-1', '--format=%cs', '--', str(path)],
            cwd=ROOT, capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or None
    except Exception:
        return None

def main():
    try:
        subprocess.run(['git', 'rev-parse', '--git-dir'], cwd=ROOT,
                       capture_output=True, check=True, timeout=10)
    except Exception:
        print('ERROR: 不是 git 仓库', file=sys.stderr); return 2

    stale, noday = [], []
    rows = []
    for f in sorted(DOCS.glob('*.md')):
        text = f.read_text(encoding='utf-8')
        m = DATE_RE.search(text)
        claimed = m.group(1) if m else None
        actual = git_date(f)
        rows.append((f.name, claimed, actual))
        if claimed is None:
            noday.append(f.name)
        elif actual and claimed < actual:
            stale.append((f.name, claimed, actual))

    w = max(len(r[0]) for r in rows) + 2
    print(f'{"文档":<{w}}{"自称":<12}{"git 实际":<12}判定')
    print('-' * (w + 36))
    for name, claimed, actual in rows:
        if claimed is None:
            verdict = '❌ 缺『最后更新』字段'
        elif actual and claimed < actual:
            verdict = f'❌ 滞后（差 {claimed} → {actual}）'
        elif actual and claimed > actual:
            verdict = '⚠️ 超前（内容未变却改了日期？规则 5）'
        else:
            verdict = '✅'
        print(f'{name:<{w}}{claimed or "—":<12}{actual or "—":<12}{verdict}')

    print()
    if stale:
        print(f'❌ {len(stale)} 份文档的日期滞后于实际改动:')
        for name, c, a in stale:
            print(f'   {name}: {c} → 应为 {a}')
    if noday:
        print(f'❌ {len(noday)} 份文档缺『最后更新』字段: {", ".join(noday)}')
    if not stale and not noday:
        print('✅ 全部一致')
        return 0
    return 1

if __name__ == '__main__':
    sys.exit(main())
