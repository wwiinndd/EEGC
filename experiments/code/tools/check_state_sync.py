#!/usr/bin/env python3
"""状态同步检查（`19-state-sync.md` §3 / 规则 8–10）。

检查四件事：
  ① `O-x` 被活动任务引用时，状态必须仍是 open/partial；
  ② `TODO.md` 的状态语义：四态词、blocked 必须有「需要你」、done 必须有证据链接；
  ③ `TODO.md` 提到的 `T-xxx` 必须在 `01-task-board.md` 中存在；
  ④ `data/registry.yaml` 的修改日期不得晚于 `O-1` 的复核日期（⚠️ 警告）。

退出码：0 = 通过（允许警告）；1 = 有失败；2 = 环境问题（缺文件）。
"""

import argparse
import datetime as _dt
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

O_STATUS = {"open", "partial", "closed", "superseded"}
T_STATUS = {"todo", "in_progress", "blocked", "review", "done", "cancelled"}
TODO_STATUS = {"todo", "in_progress", "blocked", "done"}
EMPTY = {"", "—", "-", "–", "无", "none", "n/a"}

DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def cells(line):
    s = line.strip()
    if not (s.startswith("|") and s.endswith("|")):
        return None
    return [c.strip() for c in s[1:-1].split("|")]


def token(cell, allowed=None):
    """从 Markdown 单元格取第一个状态词，去掉 ** ~~ 与括号说明。"""
    cleaned = cell.replace("*", "").replace("~", "").strip()
    m = re.match(r"([a-z_]+)", cleaned)
    if not m:
        return None
    return m.group(1) if allowed is None else (m.group(1) if m.group(1) in allowed else None)


def section(text, start_marker):
    i = text.find(start_marker)
    if i < 0:
        return ""
    j = text.find("\n## ", i + len(start_marker))
    return text[i:j if j >= 0 else len(text)]


def parse_open_questions(path):
    text = path.read_text(encoding="utf-8")
    sec = section(text, "## 5. 前置条件")
    out = {}
    for line in sec.splitlines():
        c = cells(line)
        if not c or len(c) < 4:
            continue
        m = re.search(r"O-(\d+)", c[0])
        if not m:
            continue
        oid = "O-" + m.group(1)
        dm = DATE_RE.search(c[2]) or DATE_RE.search(c[3])
        out[oid] = {
            "status": token(c[2], O_STATUS),
            "status_raw": c[2],
            "evidence": c[3],
            "date": dm.group(0) if dm else None,
        }
    return out


def parse_tasks(path):
    text = path.read_text(encoding="utf-8")
    out = {}
    for line in text.splitlines():
        c = cells(line)
        if not c or len(c) < 7:
            continue
        tid = c[0].strip("`").strip()
        if not re.fullmatch(r"T-\d{3}", tid):
            continue
        out[tid] = {
            "blocker": c[3],
            "status": token(c[-1], T_STATUS),
            "status_raw": c[-1],
        }
    return out


def parse_todo(path):
    text = path.read_text(encoding="utf-8")
    out = {}
    for line in text.splitlines():
        c = cells(line)
        if not c or len(c) < 4:
            continue
        tid = c[0].replace("*", "").strip()
        if not re.fullmatch(r"TODO-\d{3}", tid):
            continue
        out[tid] = {
            "status": token(c[2], TODO_STATUS),
            "status_raw": c[2],
            "evidence": c[3],
            "need": c[4] if len(c) > 4 else "",
            "line": line,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--registry", default=None)
    args = ap.parse_args()

    root = pathlib.Path(args.root)
    o_path = root / "docs" / "analagent" / "00-scope.md"
    t_path = root / "docs" / "analagent" / "01-task-board.md"
    todo_path = root / "TODO.md"
    reg_path = pathlib.Path(args.registry) if args.registry else root / "data" / "registry.yaml"

    for p in (o_path, t_path, todo_path):
        if not p.exists():
            print(f"ERROR: 缺少文件 {p}", file=sys.stderr)
            return 2

    errors, warnings = [], []
    oqs = parse_open_questions(o_path)
    tasks = parse_tasks(t_path)
    todos = parse_todo(todo_path)

    if not oqs:
        errors.append("00-scope.md §5：未解析到任何 O-x 行（表格式变了？）")
    if not tasks:
        errors.append("01-task-board.md：未解析到任何 T-xxx 行（表格式变了？）")
    if not todos:
        warnings.append("TODO.md：未解析到任何 TODO-xxx 行（若本文件已清空可忽略）")

    # ① 活动任务引用的 O-x 不得已闭合
    for tid, t in sorted(tasks.items()):
        if t["status"] in {"done", "cancelled"}:
            continue
        for m in re.finditer(r"(?<![A-Za-z])O-(\d+)", t["blocker"]):
            oid = "O-" + m.group(1)
            if oid not in oqs:
                errors.append(f"{tid} 的阻塞列引用了不存在的 {oid}")
                continue
            if oqs[oid]["status"] is None:
                errors.append(f"{oid} 的状态词无法解析：{oqs[oid]['status_raw']!r}")
            elif oqs[oid]["status"] not in {"open", "partial"}:
                errors.append(
                    f"{tid} 仍被 {oid} 阻塞，但 {oid} 状态是 {oqs[oid]['status']}（见 00-scope §5）"
                )

    # ② TODO.md 状态语义
    for tid, t in sorted(todos.items()):
        if t["status"] is None:
            errors.append(f"{tid} 状态不合法（只允许 {sorted(TODO_STATUS)}）：{t['status_raw']!r}")
            continue
        ev = t["evidence"]
        if not ev or ev.replace("*", "").strip() in EMPTY:
            errors.append(f"{tid} 缺「证据/下一步」")
        if t["status"] == "done" and not re.search(r"\]\(|`[^`]+`|\bcommit\b", ev):
            errors.append(f"{tid} 标 done 但证据列没有链接/命令/commit")
        if t["status"] == "blocked":
            need = t["need"].replace("*", "").strip()
            if need in EMPTY:
                errors.append(f"{tid} 标 blocked 但「需要你」为空")

    # ③ TODO.md 提到的 T-xxx 必须存在
    for tid, t in sorted(todos.items()):
        for m in re.finditer(r"T-(\d{3})", t["line"]):
            ref = "T-" + m.group(1)
            if ref not in tasks:
                errors.append(f"{tid} 引用了不存在的 {ref}")

    # ④ registry 新鲜度（警告）
    if reg_path.exists() and "O-1" in oqs:
        reg_date = _dt.date.fromtimestamp(reg_path.stat().st_mtime)
        o = oqs["O-1"]
        if o["status"] in {"open", "partial"} and o["date"]:
            try:
                reviewed = _dt.date.fromisoformat(o["date"])
            except ValueError:
                reviewed = None
            if reviewed and reviewed < reg_date:
                warnings.append(
                    f"O-1 复核日期 {reviewed} 早于 data/registry.yaml 修改日期 {reg_date}；请复核后再改状态"
                )

    # 输出
    o_summary = ", ".join(f"{k}={v['status']}" for k, v in sorted(oqs.items())) or "无"
    print(f"O-x: {o_summary}")
    print(f"T-xxx: {len(tasks)} 条；TODO-xxx: {len(todos)} 条")
    for w in warnings:
        print(f"⚠️  {w}")
    for e in errors:
        print(f"❌ {e}")
    if errors:
        print(f"\nFAIL: {len(errors)} 个错误，{len(warnings)} 个警告")
        return 1
    print(f"\nPASS: 0 个错误，{len(warnings)} 个警告")
    return 0


if __name__ == "__main__":
    sys.exit(main())
