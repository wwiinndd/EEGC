#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""session_view.py — 查看 DSH 会话交互记录（session.v4.jsonl.zstd）。

用法：
  python3 tools/session_view.py --list
  python3 tools/session_view.py --session <id|path>            # 用户/助手文本 + 工具调用
  python3 tools/session_view.py --session <id> --tools         # 只列工具调用/结果
  python3 tools/session_view.py --session <id> --full          # 含工具结果全文（截断）
  python3 tools/session_view.py --session <id> --grep BA
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path.home() / ".dsh" / "sessions" / "--home-argonaut-WeeklyRepo--"

def list_sessions():
    rows = []
    for d in ROOT.iterdir():
        if not d.is_dir(): continue
        f = d / "session.v4.jsonl.zstd"
        if not f.exists(): continue
        rows.append((f.stat().st_mtime, d.name, f))
    for mtime, sid, f in sorted(rows, reverse=True)[:20]:
        print(f"{sid}  {f.stat().st_size/1e6:.1f}MB  {f}")

def stream(path: Path):
    p = subprocess.Popen(["zstd", "-dc", str(path)], stdout=subprocess.PIPE, text=True)
    assert p.stdout
    for line in p.stdout:
        line = line.strip()
        if not line: continue
        try: yield json.loads(line)
        except Exception: continue

def text_of(content):
    out = []
    for b in content or []:
        if b.get("type") == "text": out.append(b.get("text", ""))
    return "".join(out).strip()

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=None, help="会话 id 或 session.v4.jsonl.zstd 路径")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--tools", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--grep", default=None)
    ap.add_argument("--tail", type=int, default=0)
    args = ap.parse_args(argv)
    if args.list or not args.session:
        list_sessions(); return 0
    path = Path(args.session)
    if not path.exists():
        path = ROOT / args.session / "session.v4.jsonl.zstd"
    if not path.exists():
        raise SystemExit(f"找不到会话：{args.session}")
    events = list(stream(path))
    if args.tail:
        events = events[-args.tail:]
    for e in events:
        t = e.get("type"); d = e.get("data") or {}
        line = None
        if t == "user/message" and not args.tools:
            line = "USER: " + text_of(d.get("content"))
        elif t == "assistant/message" and not args.tools:
            msg = d.get("message") or {}
            txt = text_of(msg.get("content"))
            calls = [b for b in (msg.get("content") or []) if b.get("type") == "tool-call"]
            if txt: line = "ASSISTANT: " + txt
            if calls:
                names = ", ".join(f"{c.get('name')}({str(c.get('arguments'))[:120]})" for c in calls)
                line = (line + "\n" if line else "") + "  TOOL_CALL: " + names
        elif t == "tool/result" and (args.tools or args.full):
            msg = d.get("message") or {}
            content = text_of(msg.get("content"))
            line = "  RESULT: " + (content[:800] + ("…" if len(content) > 800 else ""))
        if line is None: continue
        if args.grep and args.grep.lower() not in line.lower(): continue
        print(line)
        print()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
