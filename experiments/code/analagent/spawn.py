#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analagent.spawn — 最小角色会话封装（T-075 runner 的起点）

职责只有三件：
  1. 启动 dsh headless 会话（--json），把任务从 stdin 传入；
  2. **强制 DSH_TOOLS_MODE=native**，不允许继承环境里的 ptc；
  3. 解析 NDJSON，返回 session_id / final / tool_call；发现 run_code 直接拒绝。

这不是完整 ANALAgent（T-020），只是把"实测发现的能力边界"固定成一个可测试入口。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


class SpawnError(RuntimeError):
    """角色会话启动/协议错误。"""


def _parse_events(stdout: str) -> dict:
    session_id = None
    final_text = None
    error_message = None
    tool_calls: list[dict] = []
    run_code = False
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        etype = event.get("type")
        if etype == "session":
            session_id = event.get("sessionId") or session_id
        elif etype == "tool_call":
            tool_calls.append({"callId": event.get("callId"), "tool": event.get("tool")})
            if event.get("tool") == "run_code":
                run_code = True
        elif etype == "final":
            final_text = event.get("text")
        elif etype == "error":
            error_message = event.get("message") or event.get("error") or "error event"
    if run_code:
        raise SpawnError("检测到 run_code：本次会话不是 native 模式，拒绝记录")
    return {
        "session_id": session_id,
        "final_text": final_text,
        "tool_calls": tool_calls,
        "error_message": error_message,
    }


def spawn_role(
    task: str,
    *,
    cwd: str | Path,
    profile: str = "headless",
    session_id: str | None = None,
    timeout_s: int = 1800,
    dsh_bin: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict:
    """启动一次角色会话；返回可落盘的记录（含 tool_mode=native）。"""
    if not task.strip():
        raise SpawnError("task 不能为空")
    dsh = dsh_bin or os.environ.get("DSH_BIN") or shutil.which("dsh")
    if not dsh:
        raise SpawnError("找不到 dsh；设置 DSH_BIN 或把 dsh 放进 PATH")

    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    # 最后写：任何 extra_env 都不能把模式改回 ptc
    env["DSH_TOOLS_MODE"] = "native"

    cmd = [dsh, "--profile", profile, "--json"]
    if session_id:
        cmd.extend(["--session-id", session_id])
    cmd.append("-")  # task 从 stdin 读

    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        stdout, stderr = proc.communicate(task, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        raise SpawnError(f"角色会话超时（{timeout_s}s）")

    parsed = _parse_events(stdout)
    return {
        "schema": "analagent.spawn.v1",
        "tool_mode": "native",
        "dsh_bin": dsh,
        "profile": profile,
        "cwd": str(Path(cwd).resolve()),
        "requested_session_id": session_id,
        "session_id": parsed["session_id"],
        "returncode": proc.returncode,
        "final_text": parsed["final_text"],
        "error_message": parsed["error_message"],
        "tool_calls": parsed["tool_calls"],
        "tool_call_count": len(parsed["tool_calls"]),
        "stderr_tail": stderr[-2000:],
    }


def write_record(record: dict, path: str | Path) -> None:
    """把 spawn 记录写成 JSON（run 启动日志的一部分）。"""
    payload = json.dumps(record, ensure_ascii=False, indent=1) + "\n"
    Path(path).write_text(payload, encoding="utf-8")
