#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""session_metrics.py — 把 DSH 会话日志聚合为 session_metrics/v1 遥测。

数据源（三层，见 docs/analagent/33-session-telemetry.md）：
  1. 聊天会话：~/.dsh/sessions/--home-argonaut-WeeklyRepo--/session-*/session.v4.jsonl.zstd
  2. 角色会话：<repo>/.dsh-home/sessions/--...-runs-<run_id>-roles-<role>--/<sid>/…
  3. 子智能体：同一聊天根下的 <uuid>/session.v4.jsonl.zstd（目录名不带 session- 前缀）

输出（默认 data/session_traces/）：
  manifest.jsonl  每会话一行：路径/sha256/大小/来源/run/role/时间/事件数
  metrics.jsonl   每会话一行：turn/step/tool/错误/token/耗时/压缩/状态

纪律（33 §4）：
  - 原始会话**不复制**，只存路径 + sha256；
  - 本工具只写 data/session_traces/，不碰 runs/ 与 experiments/；
  - 指标不替代 process.json（实验证据）。

语义（口径固定，改动需同步 33 文档）：
  - n_user_messages 只数 source.kind=="user"（真人输入）；注入的
    time-context / tool-jobs / runtime-context 等计入 n_injected_user_messages；
  - n_tool_errors 用 tool/result.message.isError（DSH 显式字段，不做文本猜测）；
  - n_job_failed 用 job/settled.status != "completed"；
  - n_retries = 同一 rootCallId 的 job/registered 次数 − 1 之和（后台任务重跑）；
  - tokens_* 汇总 assistant/message 与 compaction/summary 的 usage（真实消耗）；
  - step_ms_p50/p95 用 (turn, step) 配对的 step/start→step/end，最近秩分位；
  - n_handoffs = 真人消息里出现 handoff/交接 的条数（启发式，仅供分层）；
  - status: completed / halted / failed / empty（empty = 无 turn）。

用法：
  python3 tools/session_metrics.py                     # 全量生成
  python3 tools/session_metrics.py --since 2026-11-01  # 只看某天之后创建的会话
  python3 tools/session_metrics.py --dry-run           # 只统计，不写文件
  python3 tools/session_metrics.py --out /tmp/traces

退出码：0 = 成功；1 = 读取/解析失败；2 = 输入错误。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHAT_ROOT = Path.home() / ".dsh" / "sessions" / "--home-argonaut-WeeklyRepo--"
DEFAULT_ROLE_ROOT = ROOT / ".dsh-home" / "sessions"
DEFAULT_OUT = ROOT / "data" / "session_traces"

SCHEMA_MANIFEST = "session_manifest/v1"
SCHEMA_METRICS = "session_metrics/v1"

RUN_ROLE_RE = re.compile(r"/runs/(?P<run>[^/]+)/roles/(?P<role>[^/]+)")
EXPERIMENT_RE = re.compile(r"^exp(?P<num>\d+)-")
HANDOFF_RE = re.compile(r"handoff|交接", re.IGNORECASE)


@dataclass
class SessionFile:
    path: Path
    root: Path
    source: str  # chat / role / subagent
    kind: str  # 用于分类的根类型：chat / role


@dataclass
class Analysis:
    """单会话聚合结果的中间表示。"""

    session_id: str = ""
    source: str = ""
    run_id: str | None = None
    role: str | None = None
    experiment_id: str | None = None
    agent_preset: str | None = None
    format_version: int | None = None
    created_at_ms: int | None = None
    last_time_ms: int | None = None
    n_events: int = 0
    n_bad_lines: int = 0
    n_turns: int = 0
    n_steps: int = 0
    n_user_messages: int = 0
    n_injected_user_messages: int = 0
    n_assistant_messages: int = 0
    n_agent_relayed_messages: int = 0
    n_tool_calls: int = 0
    n_tool_results: int = 0
    n_tool_errors: int = 0
    n_jobs: int = 0
    n_job_failed: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_cache: int = 0
    tokens_cache_write: int = 0
    n_compactions: int = 0
    n_handoffs: int = 0
    step_ms: list[int] = field(default_factory=list)
    _job_roots: dict[str, int] = field(default_factory=dict)
    _step_starts: dict[tuple, int] = field(default_factory=dict)
    _last_turn_end: str | None = None


def iso(ms: int | None) -> str | None:
    if ms is None:
        return None
    return (
        datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_lines(path: Path) -> Iterator[str]:
    """按行读会话；.zstd 用 stdlib compression.zstd（3.14+）或 zstd CLI。"""
    if path.name.endswith(".zstd"):
        try:
            import compression.zstd as zstd  # Python 3.14+
        except ImportError:  # pragma: no cover - 旧解释器兜底
            yield from _iter_lines_cli(path)
            return
        with zstd.open(path, "rt", encoding="utf-8", errors="replace") as f:
            yield from f
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            yield from f


def _iter_lines_cli(path: Path) -> Iterator[str]:  # pragma: no cover - 需要外部 zstd
    import subprocess

    proc = subprocess.run(
        ["zstd", "-dc", str(path)], capture_output=True, text=True, errors="replace"
    )
    if proc.returncode != 0:
        raise RuntimeError(f"zstd 解压失败：{path}: {proc.stderr.strip()}")
    yield from proc.stdout.splitlines()


def _session_files(root: Path) -> list[Path]:
    """root 下两层：root/<bucket>/<sid>/session.v4.jsonl[.zstd]，也兼容 root/<sid>/。"""
    if not root.is_dir():
        return []
    out: list[Path] = []
    for bucket in sorted(root.iterdir()):
        if not bucket.is_dir():
            continue
        for name in ("session.v4.jsonl.zstd", "session.v4.jsonl"):
            f = bucket / name
            if f.is_file():
                out.append(f)
                continue
        for sid in sorted(bucket.iterdir()):
            if not sid.is_dir():
                continue
            for name in ("session.v4.jsonl.zstd", "session.v4.jsonl"):
                f = sid / name
                if f.is_file():
                    out.append(f)
                    break
    return out


def discover(chat_root: Path, role_root: Path) -> list[SessionFile]:
    """发现三层会话。去重按 resolve 后的路径。"""
    seen: set[Path] = set()
    found: list[SessionFile] = []

    for path in _session_files(chat_root):
        key = path.resolve()
        if key in seen:
            continue
        seen.add(key)
        sid_dir = path.parent.name
        source = "chat" if sid_dir.startswith("session-") else "subagent"
        found.append(SessionFile(path=path, root=chat_root, source=source, kind="chat"))

    for path in _session_files(role_root):
        key = path.resolve()
        if key in seen:
            continue
        seen.add(key)
        found.append(SessionFile(path=path, root=role_root, source="role", kind="role"))

    found.sort(key=lambda s: (str(s.path), s.source))
    return found


def _usage_tokens(usage: dict | None) -> tuple[int, int, int, int]:
    if not usage:
        return (0, 0, 0, 0)
    return (
        int(usage.get("inputTokens") or 0),
        int(usage.get("outputTokens") or 0),
        int(usage.get("cacheReadTokens") or 0),
        int(usage.get("cacheWriteTokens") or 0),
    )


def _user_text(data: dict) -> str:
    parts = []
    for block in data.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text") or "")
    return "".join(parts)


def analyze(f: SessionFile) -> Analysis:
    a = Analysis(source=f.source)
    header: dict | None = None
    first_time: int | None = None

    for line in _iter_lines(f.path):
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            a.n_bad_lines += 1
            continue
        if not isinstance(event, dict):
            a.n_bad_lines += 1
            continue

        a.n_events += 1
        t_ms = event.get("time")
        if isinstance(t_ms, int):
            if first_time is None:
                first_time = t_ms
            if a.last_time_ms is None or t_ms > a.last_time_ms:
                a.last_time_ms = t_ms

        etype = event.get("type")
        data = event.get("data") or {}
        if not isinstance(data, dict):
            data = {}

        if etype == "session":
            header = event
            continue

        if etype == "turn/start":
            a.n_turns += 1
        elif etype == "step/start":
            a.n_steps += 1
            a._step_starts[(data.get("turn"), data.get("step"))] = event.get("time")
        elif etype == "step/end":
            start = a._step_starts.pop((data.get("turn"), data.get("step")), None)
            if isinstance(start, int) and isinstance(event.get("time"), int):
                dt = event["time"] - start
                if dt >= 0:
                    a.step_ms.append(dt)
        elif etype == "turn/end":
            reason = data.get("reason") or {}
            a._last_turn_end = str(reason.get("kind") or "")
        elif etype == "user/message":
            source = data.get("source") or {}
            kind = source.get("kind")
            if kind == "user":
                a.n_user_messages += 1
                if HANDOFF_RE.search(_user_text(data)):
                    a.n_handoffs += 1
            else:
                a.n_injected_user_messages += 1
                if kind in {"agent-message", "subagent-settled"}:
                    a.n_agent_relayed_messages += 1
        elif etype == "assistant/message":
            a.n_assistant_messages += 1
            i, o, cr, cw = _usage_tokens(data.get("usage"))
            a.tokens_in += i
            a.tokens_out += o
            a.tokens_cache += cr
            a.tokens_cache_write += cw
        elif etype == "tool/call":
            a.n_tool_calls += 1
        elif etype == "tool/result":
            a.n_tool_results += 1
            msg = data.get("message") or {}
            if msg.get("isError") is True:
                a.n_tool_errors += 1
        elif etype == "job/registered":
            tc = data.get("toolCall") or {}
            root_call = tc.get("rootCallId") or tc.get("callId")
            if root_call:
                a._job_roots[str(root_call)] = a._job_roots.get(str(root_call), 0) + 1
        elif etype == "job/settled":
            a.n_jobs += 1
            if data.get("status") != "completed":
                a.n_job_failed += 1
        elif etype == "compaction/end":
            a.n_compactions += 1
        elif etype == "compaction/summary":
            i, o, cr, cw = _usage_tokens(data.get("usage"))
            a.tokens_in += i
            a.tokens_out += o
            a.tokens_cache += cr
            a.tokens_cache_write += cw

    if header:
        a.session_id = str(header.get("id") or f.path.parent.name)
        a.format_version = header.get("version")
        a.agent_preset = header.get("agentPreset")
        created = header.get("createdAt")
        a.created_at_ms = created if isinstance(created, int) else first_time
        cwd = str(header.get("cwd") or "")
        m = RUN_ROLE_RE.search(cwd)
        if m:
            a.run_id = m.group("run")
            a.role = m.group("role")
    else:
        a.session_id = f.path.parent.name
        a.created_at_ms = first_time

    if a.created_at_ms is None:
        a.created_at_ms = first_time
    if a.last_time_ms is None:
        a.last_time_ms = a.created_at_ms

    if a.run_id:
        exp = EXPERIMENT_RE.match(a.run_id)
        if exp:
            a.experiment_id = f"EXP-{int(exp.group('num')):03d}"

    return a


def _percentile(values: list[int], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, int(round(q * len(ordered) + 0.5)))
    rank = min(rank, len(ordered))
    return float(ordered[rank - 1])


def manifest_row(f: SessionFile, a: Analysis, size: int, digest: str) -> dict:
    return {
        "schema": SCHEMA_MANIFEST,
        "session_id": a.session_id,
        "source": a.source,
        "path": str(f.path.resolve()),
        "rel_path": str(f.path.resolve().relative_to(f.root.resolve())),
        "sha256": digest,
        "bytes": size,
        "format_version": a.format_version,
        "run_id": a.run_id,
        "role": a.role,
        "experiment_id": a.experiment_id,
        "agent_preset": a.agent_preset,
        "created_at": iso(a.created_at_ms),
        "finished_at": iso(a.last_time_ms),
        "n_events": a.n_events,
        "n_bad_lines": a.n_bad_lines,
        "n_compactions": a.n_compactions,
    }


def metrics_row(a: Analysis) -> dict:
    wall_ms = None
    if a.created_at_ms is not None and a.last_time_ms is not None:
        wall_ms = max(0, a.last_time_ms - a.created_at_ms)
    rate = (a.n_tool_errors / a.n_tool_results) if a.n_tool_results else 0.0
    retries = sum(max(0, n - 1) for n in a._job_roots.values())
    p50 = _percentile(a.step_ms, 0.50)
    p95 = _percentile(a.step_ms, 0.95)
    if a.n_turns == 0:
        status = "empty"
    elif a._last_turn_end == "error":
        status = "failed"
    elif a._last_turn_end == "completed":
        status = "completed"
    else:
        status = "halted"
    return {
        "schema": SCHEMA_METRICS,
        "session_id": a.session_id,
        "source": a.source,
        "run_id": a.run_id,
        "task_id": None,
        "experiment_id": a.experiment_id,
        "role": a.role,
        "started_at": iso(a.created_at_ms),
        "finished_at": iso(a.last_time_ms),
        "wall_ms": wall_ms,
        "n_turns": a.n_turns,
        "n_steps": a.n_steps,
        "n_user_messages": a.n_user_messages,
        "n_injected_user_messages": a.n_injected_user_messages,
        "n_assistant_messages": a.n_assistant_messages,
        "n_agent_relayed_messages": a.n_agent_relayed_messages,
        "n_tool_calls": a.n_tool_calls,
        "n_tool_results": a.n_tool_results,
        "n_tool_errors": a.n_tool_errors,
        "tool_error_rate": round(rate, 4),
        "n_jobs": a.n_jobs,
        "n_job_failed": a.n_job_failed,
        "n_retries": retries,
        "tokens_in": a.tokens_in,
        "tokens_out": a.tokens_out,
        "tokens_cache": a.tokens_cache,
        "tokens_cache_write": a.tokens_cache_write,
        "n_compactions": a.n_compactions,
        "n_handoffs": a.n_handoffs,
        "step_ms_p50": None if p50 is None else int(round(p50)),
        "step_ms_p95": None if p95 is None else int(round(p95)),
        "status": status,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(path)


def generate(
    chat_root: Path,
    role_root: Path,
    out: Path,
    since: str | None = None,
    limit: int | None = None,
    include_live: bool = False,
) -> tuple[list[dict], list[dict]]:
    files = discover(chat_root, role_root)
    live_id = os.environ.get("DSH_SESSION_ID")
    if since:
        try:
            cutoff = datetime.fromisoformat(since).replace(tzinfo=timezone.utc)
        except ValueError as exc:
            raise ValueError(f"--since 需要 ISO 日期，例如 2026-11-01：{exc}") from exc
        cutoff_ms = int(cutoff.timestamp() * 1000)
    else:
        cutoff_ms = None

    manifest: list[dict] = []
    metrics: list[dict] = []
    for f in files:
        data = f.path.read_bytes()
        digest = sha256_bytes(data)
        a = analyze(f)
        if not include_live and live_id and a.session_id == live_id:
            continue  # 正在写入的会话不进快照，否则 hash 必然漂移
        if cutoff_ms is not None and a.created_at_ms is not None and a.created_at_ms < cutoff_ms:
            continue
        manifest.append(manifest_row(f, a, len(data), digest))
        metrics.append(metrics_row(a))
        if limit is not None and len(manifest) >= limit:
            break

    order = {row["session_id"]: row["created_at"] or "" for row in manifest}
    manifest.sort(key=lambda r: (r["created_at"] or "", r["session_id"]))
    metrics.sort(key=lambda r: (order.get(r["session_id"], ""), r["session_id"]))
    return manifest, metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="聚合 DSH 会话日志为 session_metrics/v1")
    ap.add_argument("--sessions-root", default=str(DEFAULT_CHAT_ROOT), help="聊天/子智能体会话根")
    ap.add_argument("--role-root", default=str(DEFAULT_ROLE_ROOT), help="实验角色会话根")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出目录（manifest.jsonl/metrics.jsonl）")
    ap.add_argument("--since", default=None, help="只保留该日期之后创建的会话（ISO）")
    ap.add_argument("--limit", type=int, default=None, help="最多处理 N 个会话（调试）")
    ap.add_argument("--include-live", action="store_true",
                    help="包含当前活跃会话（DSH_SESSION_ID）；默认排除，避免快照 hash 立刻漂移")
    ap.add_argument("--dry-run", action="store_true", help="只统计，不写文件")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    chat_root = Path(args.sessions_root)
    role_root = Path(args.role_root)
    out = Path(args.out)
    if not chat_root.is_dir() and not role_root.is_dir():
        print(f"输入错误：两个会话根都不存在：{chat_root} / {role_root}", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit <= 0:
        print("输入错误：--limit 必须为正整数", file=sys.stderr)
        return 2

    try:
        manifest, metrics = generate(
            chat_root, role_root, out, since=args.since, limit=args.limit, include_live=args.include_live
        )
    except ValueError as exc:
        print(f"输入错误：{exc}", file=sys.stderr)
        return 2
    except (OSError, RuntimeError) as exc:
        print(f"读取失败：{exc}", file=sys.stderr)
        return 1

    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        _write_jsonl(out / "manifest.jsonl", manifest)
        _write_jsonl(out / "metrics.jsonl", metrics)

    if not args.quiet:
        by_source: dict[str, int] = {}
        for row in manifest:
            by_source[row["source"]] = by_source.get(row["source"], 0) + 1
        total = " + ".join(f"{k} {v}" for k, v in sorted(by_source.items())) or "0"
        print(f"SUMMARY: {len(manifest)} 会话（{total}）→ {out}"
              + ("（dry-run，未写文件）" if args.dry_run else "")
              + ("；已排除活跃会话" if not args.include_live and os.environ.get("DSH_SESSION_ID") else ""))
        failed = [m["session_id"] for m, r in zip(manifest, metrics) if r["status"] == "failed"]
        if failed:
            print(f"  状态 failed：{len(failed)} 个会话（{', '.join(failed[:3])}…）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
