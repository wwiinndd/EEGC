#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_session_traces.py — 会话遥测门禁（33 §5.4）。

校验 data/session_traces/ 的 manifest/metrics：
  1. 两个文件存在、为合法 JSONL、schema 正确；
  2. session_id 不重复，manifest 与 metrics 一一对应；
  3. 每个会话文件仍存在，bytes/sha256 与 manifest 一致；
  4. 覆盖：两个会话根下发现的每个会话都在 manifest 里（且没有多余条目）。

用法：
  python3 tools/check_session_traces.py
  python3 tools/check_session_traces.py --out data/session_traces --no-coverage
退出码：0 = 一致；1 = 有漂移/缺漏；2 = 输入错误。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.session_metrics import (  # noqa: E402
    DEFAULT_CHAT_ROOT,
    DEFAULT_OUT,
    DEFAULT_ROLE_ROOT,
    SCHEMA_MANIFEST,
    SCHEMA_METRICS,
    discover,
    sha256_file,
)


def _is_live(path: Path, live_id: str | None) -> bool:
    """当前会话仍在写入，它的 hash 在快照后必然漂移；不参与严格校验。"""
    if not live_id:
        return False
    return path.parent.name == live_id or path.parent.name.endswith(live_id)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} 不是合法 JSON：{exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno} 不是 JSON 对象")
            rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="校验 session_traces 的 manifest/metrics 一致性")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--sessions-root", default=str(DEFAULT_CHAT_ROOT))
    ap.add_argument("--role-root", default=str(DEFAULT_ROLE_ROOT))
    ap.add_argument("--no-coverage", action="store_true", help="跳过会话目录覆盖检查")
    args = ap.parse_args(argv)

    out = Path(args.out)
    manifest_path = out / "manifest.jsonl"
    metrics_path = out / "metrics.jsonl"
    if not manifest_path.is_file() or not metrics_path.is_file():
        print(f"输入错误：缺少 {manifest_path} 或 {metrics_path}", file=sys.stderr)
        return 2

    try:
        manifest = load_jsonl(manifest_path)
        metrics = load_jsonl(metrics_path)
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}")
        return 1

    problems: list[str] = []

    for row in manifest:
        if row.get("schema") != SCHEMA_MANIFEST:
            problems.append(f"manifest schema 错误：{row.get('session_id')} -> {row.get('schema')}")
    for row in metrics:
        if row.get("schema") != SCHEMA_METRICS:
            problems.append(f"metrics schema 错误：{row.get('session_id')} -> {row.get('schema')}")

    ids = [row.get("session_id") for row in manifest]
    dupes = {sid for sid in ids if ids.count(sid) > 1}
    if dupes:
        problems.append(f"session_id 重复：{', '.join(sorted(dupes))}")

    m_ids = {row.get("session_id") for row in manifest}
    t_ids = {row.get("session_id") for row in metrics}
    if m_ids != t_ids:
        only_m = sorted(m_ids - t_ids)
        only_t = sorted(t_ids - m_ids)
        if only_m:
            problems.append(f"metrics 缺少会话：{', '.join(only_m[:5])}")
        if only_t:
            problems.append(f"manifest 缺少会话：{', '.join(only_t[:5])}")

    live_id = os.environ.get("DSH_SESSION_ID")
    live_skipped = 0
    checked = 0
    for row in manifest:
        path = Path(row.get("path") or "")
        if _is_live(path, live_id):
            live_skipped += 1
            continue
        if not path.is_file():
            problems.append(f"会话文件不存在：{path}")
            continue
        size = path.stat().st_size
        if size != row.get("bytes"):
            problems.append(f"大小漂移：{path}（manifest {row.get('bytes')} ≠ 实际 {size}）")
            continue
        digest = sha256_file(path)
        if digest != row.get("sha256"):
            problems.append(f"sha256 漂移：{path}")
            continue
        checked += 1

    if not args.no_coverage:
        chat_root = Path(args.sessions_root)
        role_root = Path(args.role_root)
        if not chat_root.is_dir() and not role_root.is_dir():
            print(f"输入错误：两个会话根都不存在：{chat_root} / {role_root}", file=sys.stderr)
            return 2
        discovered = {
            str(f.path.resolve()) for f in discover(chat_root, role_root)
            if not _is_live(f.path, live_id)
        }
        listed = {
            str(Path(row.get("path") or "").resolve()) for row in manifest
            if not _is_live(Path(row.get("path") or ""), live_id)
        }
        missing = sorted(discovered - listed)
        extra = sorted(listed - discovered)
        if missing:
            problems.append(f"{len(missing)} 个会话未进 manifest，例如：{missing[0]}")
        if extra:
            problems.append(f"{len(extra)} 个 manifest 条目不在会话根内，例如：{extra[0]}")

    if problems:
        for p in problems[:40]:
            print(f"[FAIL] {p}")
        if len(problems) > 40:
            print(f"[FAIL] …另有 {len(problems) - 40} 条")
        print(f"SUMMARY: FAIL — {len(problems)} 个问题（已校验 {checked}/{len(manifest)} 个会话）")
        return 1

    note = ""
    if live_skipped:
        note = f"，跳过活跃会话 {live_skipped} 个（{live_id}）"
    print(f"SUMMARY: PASS — {len(manifest)} 个会话，{checked} 个路径/hash 一致"
          + ("（已跳过覆盖检查）" if args.no_coverage else "，目录无缺漏") + note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
