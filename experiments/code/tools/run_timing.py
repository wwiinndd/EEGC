#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_timing.py — 为每个 run 记录墙钟与带时间戳的时间线（`run_timing/v1`）。

为什么需要：`runs/<rid>/` 里已有的成本记录分散在 `meta.json`（插件 run 的
`created_at/completed_at/wall_clock_s`）、产物 JSON 的 `elapsed_s`、日志的相对秒数
（`loso 40/88 (158s)`）；目录本身没有「这篇 run 什么时候开始、什么时候结束、中间
里程碑在哪」的统一记录。本工具把它们收敛成一个**自包含**的 `runs/<rid>/timing.json`。

记录口径（与 `12-metrics.md` §6septies-bis 的 `wallclock_by_arm`、`15-experiment-design.md`
§6.3 的成本层一致）：
  - `started_at` / `finished_at`：UTC ISO-8601（`...Z`）；
  - `wall_clock_s`：run 的墙钟耗时（秒）；不含人工写规则的时间，只算这一次运行；
  - `timeline`：按时间排序的里程碑（start → 产物/日志/调用 → finish），每条带绝对时间
    与相对 `offset_s`；
  - 每条结论都带来源：`time_source`（时间戳从哪来）、`duration_source`（耗时取哪一项），
    以及 `quality`（`measured` / `mixed` / `derived` / `unavailable`）——**不猜**。

数据源与优先级（高 → 低）：
  1. `marker`：本工具的 `start` / `event` / `finish` 子命令写入的标记（新 run 用，最精确）；
  2. `meta`：`meta.json` 的 `created_at` / `completed_at` / `wall_clock_s`（插件 harness）；
  3. `artifact`：产物 JSON 顶层的 `elapsed_s` / `wall_clock_s`（脚本自报，实测）；
  4. `fs`：文件系统的 birth time（`stat -c %w`）与 mtime（派生，精度取决于写入粒度）。

诚实性约束：
  - `elapsed_s`（脚本自报）与文件系统跨度 `fs_span_s` 不一致时，两个都保留，并在 `notes` 里写明；
  - 没有可靠时间戳时写 `quality: "unavailable"` 与原因，**不编造**；
  - 回填只读 `runs/`，只写 `runs/<rid>/timing.json` 与可选的 `runs/TIMINGS.md`。

用法：
  python3 tools/run_timing.py backfill              # 给缺 timing.json 的 run 回填
  python3 tools/run_timing.py backfill --force      # 重算（不覆盖 marker 记录）
  python3 tools/run_timing.py report                # 打印总表
  python3 tools/run_timing.py report --md runs/TIMINGS.md
  python3 tools/run_timing.py check                 # 门禁：覆盖 + schema + 一致性
  python3 tools/run_timing.py start  --run runs/<rid>            # 开跑前（写 started_at）
  python3 tools/run_timing.py event  --run runs/<rid> --event "..."   # 中途里程碑
  python3 tools/run_timing.py finish --run runs/<rid>            # 结束时（写 finished_at）

退出码：0 = 成功/一致；1 = 门禁失败；2 = 输入错误。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "run_timing/v1"
TIMING_NAME = "timing.json"
WAIVER_NAME = "timing_waiver.json"
SKIP_NAMES = {TIMING_NAME}
MAX_TIMELINE = 200
# 强制精确计时的起始日：这一天及之后创建的 run 必须由 marker 或 meta 记时；
# 更早的 run 允许文件系统派生（历史不追）。门禁可用 --since 覆盖。
STRICT_SINCE = "2026-11-20"
LOG_RE = re.compile(r"\((\d+(?:\.\d+)?)\s*s\)")
RUN_DATE_RE = re.compile(r"(20\d{6})")


# ---------------------------------------------------------------------------
# 时间与 IO 工具
# ---------------------------------------------------------------------------

def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_iso(text: str | None) -> datetime | None:
    if not text:
        return None
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return data if isinstance(data, dict) else None


_birth_cache: dict[str, float | None] = {}


def birth_ts(path: Path) -> float | None:
    """返回 birth time（epoch 秒）；拿不到就 None。

    Python 在 Linux 上没有 `st_birthtime`，退回 `stat -c %w`（GNU coreutils）。
    """
    key = str(path)
    if key in _birth_cache:
        return _birth_cache[key]
    ts: float | None = None
    st = os.stat(path)
    bt = getattr(st, "st_birthtime", None)
    if isinstance(bt, (int, float)) and bt > 0:
        ts = float(bt)
    else:
        try:
            out = subprocess.run(
                ["stat", "-c", "%w", str(path)],
                check=True, capture_output=True, text=True,
            ).stdout.strip()
            if out and out != "-":
                # 形如 "2026-11-18 15:04:09.193424992 +0800"（纳秒 9 位，strptime 只吃 6 位）
                m = re.match(r"(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2})(?:\.(\d+))? ([+-]\d{4})$", out)
                if m:
                    frac = ((m.group(3) or "") + "000000")[:6]
                    ts = datetime.strptime(
                        f"{m.group(1)} {m.group(2)}.{frac} {m.group(4)}",
                        "%Y-%m-%d %H:%M:%S.%f %z",
                    ).timestamp()
        except (subprocess.CalledProcessError, ValueError, OSError):
            ts = None
    _birth_cache[key] = ts
    return ts


def run_files(run_dir: Path) -> list[Path]:
    """run 目录下的常规文件（递归、跳过 timing.json 与隐藏文件）。"""
    files: list[Path] = []
    for root, dirs, names in os.walk(run_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for name in names:
            if name in SKIP_NAMES or name.startswith("."):
                continue
            p = Path(root) / name
            if p.is_file():
                files.append(p)
    return files


def rel(run_dir: Path, path: Path) -> str:
    try:
        return str(path.relative_to(run_dir))
    except ValueError:
        return str(path)


def run_date(run_id: str) -> date | None:
    """从 run_id 里取日期（形如 ...-20261120 或 ...-20261120-123456）。"""
    m = RUN_DATE_RE.search(run_id)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d").date()
    except ValueError:
        return None


def read_waiver(run_dir: Path) -> dict[str, Any] | None:
    """`timing_waiver.json`：显式豁免理由（自动计时不可用时的逃生口）。"""
    data = read_json(run_dir / WAIVER_NAME)
    if data and str(data.get("reason") or "").strip():
        return data
    return None


# ---------------------------------------------------------------------------
# 数据源抽取
# ---------------------------------------------------------------------------

def meta_times(run_dir: Path) -> dict[str, Any]:
    meta = read_json(run_dir / "meta.json") or {}
    created = parse_iso(meta.get("created_at"))
    completed = parse_iso(meta.get("completed_at"))
    wall = meta.get("wall_clock_s")
    return {
        "started": created,
        "finished": completed,
        "wall_s": float(wall) if isinstance(wall, (int, float)) else None,
        "status": meta.get("status"),
    }


def artifact_durations(run_dir: Path) -> list[dict[str, Any]]:
    """产物 JSON 顶层的 elapsed_s / wall_clock_s（实测），排除 meta.json（单独处理）。"""
    out: list[dict[str, Any]] = []
    for path in run_files(run_dir):
        if path.suffix.lower() != ".json" or path.name == "meta.json":
            continue
        data = read_json(path)
        if not data:
            continue
        val = None
        key = None
        for k in ("elapsed_s", "wall_clock_s"):
            v = data.get(k)
            if isinstance(v, (int, float)) and v > 0:
                val, key = float(v), k
                break
        if val is None:
            continue
        out.append({
            "path": rel(run_dir, path),
            "key": key,
            "value": val,
            "mtime": path.stat().st_mtime,
        })
    out.sort(key=lambda r: (r["value"], r["path"]))
    return out


def log_milestones(run_dir: Path) -> list[dict[str, Any]]:
    """日志里的相对秒数里程碑：`loso 40/88 (158s)` → offset_s=158。"""
    events: list[dict[str, Any]] = []
    logs = [p for p in run_files(run_dir) if p.suffix in {".log", ".out", ".txt"}]
    for path in sorted(logs):
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        found: list[dict[str, Any]] = []
        for line in lines:
            m = LOG_RE.search(line)
            if not m:
                continue
            offset = float(m.group(1))
            text = line.strip()
            if len(text) > 160:
                text = text[:157] + "..."
            found.append({"offset_s": offset, "event": text})
        if not found:
            continue
        mtime = path.stat().st_mtime
        # 日志最后一条带偏移的行写于 mtime 附近 ⇒ 脚本 t0 ≈ mtime − 最大偏移
        anchor = mtime - max(e["offset_s"] for e in found)
        for e in found:
            e["at"] = anchor + e["offset_s"]
            e["file"] = rel(run_dir, path)
        events.extend(found)
    events.sort(key=lambda e: e["at"])
    return events


def live_usage_clock(run_dir: Path) -> dict[str, Any] | None:
    """L 臂 live_usage.jsonl：首末调用的 elapsed_s（脚本内累计秒）。"""
    paths = sorted(run_dir.rglob("live_usage.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not paths:
        return None
    path = paths[0]  # 同 run 多次 L 批次（l-arm / l-arm-v2）取最新写入的那个
    first = last = None
    n = 0
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                elapsed = rec.get("elapsed_s")
                if isinstance(elapsed, (int, float)):
                    n += 1
                    first = float(elapsed) if first is None else first
                    last = float(elapsed)
    except OSError:
        return None
    if first is None:
        return None
    return {"path": rel(run_dir, path), "first_s": first, "last_s": last, "n": n,
            "mtime": path.stat().st_mtime}


def fs_span(run_dir: Path, files: list[Path]) -> tuple[float | None, float | None]:
    """返回 (started_epoch, finished_epoch)：目录/文件最早的活动时间 + 最晚写入时间。

    优先用 birth time（目录创建、文件创建）；拿不到时退回 mtime。
    """
    starts: list[float] = []
    ends: list[float] = []
    # 目录本身只用于起点（创建时间）；终点必须只看文件，否则写 timing.json 会改动目录 mtime
    dst = run_dir.stat()
    db = birth_ts(run_dir)
    starts.append(min(db, dst.st_mtime) if db is not None else dst.st_mtime)
    for p in files:
        st = p.stat()
        ends.append(st.st_mtime)
        b = birth_ts(p)
        # 每个路径取「birth/mtime 里更早的那个」：正常创建时 birth 更早；
        # 拷贝/checkout 出来的文件 birth 晚于保留下来的 mtime，取 mtime 才不会倒挂。
        starts.append(min(b, st.st_mtime) if b is not None else st.st_mtime)
    return (min(starts) if starts else None, max(ends) if ends else None)


def load_timing(run_dir: Path) -> dict[str, Any] | None:
    p = run_dir / TIMING_NAME
    if not p.is_file():
        return None
    data = read_json(p)
    if not data or data.get("schema") != SCHEMA:
        return None
    return data


# ---------------------------------------------------------------------------
# 构建记录
# ---------------------------------------------------------------------------

def build_record(run_dir: Path, *, now: datetime | None = None) -> dict[str, Any]:
    now = now or utcnow()
    files = run_files(run_dir)
    meta = meta_times(run_dir)
    arts = artifact_durations(run_dir)
    milestones = log_milestones(run_dir)
    usage = live_usage_clock(run_dir)
    fs_start, fs_end = fs_span(run_dir, files)

    notes: list[str] = []
    started: datetime | None = None
    finished: datetime | None = None
    time_source = "fs"
    best_art = max(arts, key=lambda r: r["value"]) if arts else None

    if meta["started"] and meta["finished"]:
        started, finished = meta["started"], meta["finished"]
        time_source = "meta"
    elif best_art is not None:
        # 脚本自报耗时 + 产物写盘时刻 ⇒ 反推计算窗口（目录可能先于/晚于计算创建）
        finished = datetime.fromtimestamp(best_art["mtime"], tz=timezone.utc)
        started = datetime.fromtimestamp(best_art["mtime"] - best_art["value"], tz=timezone.utc)
        time_source = "artifact"
        notes.append(
            f"时间戳由 {best_art['path']} 的 mtime 与 elapsed_s={best_art['value']:.1f}s 反推"
        )
    else:
        started = meta["started"]
        finished = meta["finished"]
        if started is None and fs_start is not None:
            started = datetime.fromtimestamp(fs_start, tz=timezone.utc)
        if finished is None and fs_end is not None:
            finished = datetime.fromtimestamp(fs_end, tz=timezone.utc)
        time_source = "meta" if meta["started"] else "fs"

    fs_span_s: float | None = None
    if fs_start is not None and fs_end is not None and fs_end - fs_start >= 1.0:
        fs_span_s = round(fs_end - fs_start, 3)

    # 耗时：meta > 产物 JSON > 文件系统跨度
    wall_s: float | None = None
    duration_source = "unavailable"
    if meta["wall_s"]:
        wall_s, duration_source = meta["wall_s"], "meta"
    elif best_art is not None:
        wall_s, duration_source = best_art["value"], f"artifact:{best_art['path']}#{best_art['key']}"
    elif fs_span_s is not None:
        wall_s, duration_source = fs_span_s, "fs"

    if fs_span_s is not None and fs_span_s > 7200:
        notes.append(
            f"文件系统跨度 {fs_span_s / 3600:.2f} h 偏大：可能包含事后补写/跨天空闲，"
            "不是纯计算耗时（有 elapsed_s/meta 时以它们为准）"
        )

    # 交叉核对：脚本自报耗时 vs 文件系统跨度
    if best_art is not None and fs_span_s is not None:
        if abs(fs_span_s - best_art["value"]) > max(30.0, 0.25 * best_art["value"]):
            notes.append(
                f"elapsed_s={best_art['value']:.1f}s（{best_art['path']}）与文件系统跨度 {fs_span_s:.1f}s 差异 "
                f"{fs_span_s - best_art['value']:+.1f}s；两者都保留"
            )

    # 质量
    if not files:  # 空目录：没有可计时的工作
        started = finished = None
        wall_s, duration_source, quality = None, "unavailable", "unavailable"
        fs_span_s = None
        notes.append("run 目录为空：没有产物/日志，无法计时")
    elif wall_s is None:
        quality = "unavailable"
        notes.append("有文件但没有可用的耗时来源（没有 elapsed_s/meta/marker，"
                     "或文件写入集中在同一秒）")
    elif duration_source == "fs":
        quality = "derived"
        notes.append("耗时由文件系统 birth/mtime 派生；写入粒度决定精度")
    elif duration_source.startswith("artifact") and time_source in {"fs", "artifact"}:
        quality = "mixed"
        notes.append("耗时来自脚本自报，时间戳来自文件系统")
    else:
        quality = "measured"

    # 时间线：用各文件自己的 mtime / 日志反推的 t0 定位，避免整体偏移
    timeline: list[dict[str, Any]] = []
    dropped_art = 0
    if started is not None:
        base = started.timestamp()
        timeline.append({"at": iso(started), "event": "start", "source": time_source})
        for a in arts:
            at = a["mtime"]
            if at < base - 1.0:
                dropped_art += 1
                continue
            if finished is not None and at > finished.timestamp() + 1.0:
                dropped_art += 1
                continue
            timeline.append({
                "at": iso(datetime.fromtimestamp(at, tz=timezone.utc)),
                "offset_s": round(at - base, 1),
                "event": f"artifact:{a['path']}（{a['key']}={a['value']:.1f}s）",
                "source": "artifact",
            })
        for m in milestones:
            if wall_s is not None and m["offset_s"] > wall_s + 120:
                continue  # 日志里混入的旧批次里程碑（偏移超过本次耗时）
            at = base + m["offset_s"] if time_source != "fs" else m["at"]
            if at < base - 1.0:
                continue
            timeline.append({
                "at": iso(datetime.fromtimestamp(at, tz=timezone.utc)),
                "offset_s": round(at - base, 1),
                "event": m["event"],
                "source": "log",
                "file": m["file"],
            })
        if usage:
            umt = usage["mtime"]
            for key, label in (("first_s", "llm-calls 首次调用"), ("last_s", "llm-calls 末次调用")):
                if wall_s is not None and usage[key] > wall_s + 120:
                    continue
                at = umt - usage["last_s"] + usage[key]
                if at < base - 1.0:
                    continue
                timeline.append({
                    "at": iso(datetime.fromtimestamp(at, tz=timezone.utc)),
                    "offset_s": round(at - base, 1),
                    "event": f"{label}（{usage['path']}，共 {usage['n']} 次）",
                    "source": "artifact",
                })
    if dropped_art:
        notes.append(f"{dropped_art} 个产物写入早于开始或晚于结束（旧批次/事后补写），未列入时间线")
    if finished is not None:
        timeline.append({"at": iso(finished), "event": "finish", "source": time_source})

    # 里程碑不能晚于 finish；超出的截断到 finished_at 并记录
    if finished is not None and timeline:
        limit = finished.timestamp()
        late = [e for e in timeline if (parse_iso(e["at"]) or finished).timestamp() > limit + 1.0]
        if late:
            notes.append(f"{len(late)} 条里程碑晚于 finished_at，已截断到 finish")
            for e in late:
                e["at"] = iso(finished)
                e.pop("offset_s", None)
    timeline.sort(key=lambda e: e["at"])
    # 去重（同秒同事件），并限制规模：保留头尾与均匀抽样
    seen: set[tuple[str, str]] = set()
    uniq: list[dict[str, Any]] = []
    for e in timeline:
        key = (e["at"], e["event"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(e)
    if len(uniq) > MAX_TIMELINE:
        head, tail = uniq[:20], uniq[-20:]
        middle = uniq[20:-20]
        step = max(1, len(middle) // (MAX_TIMELINE - 40))
        uniq = head + middle[::step][: MAX_TIMELINE - 40] + tail
        notes.append(f"时间线共 {len(timeline)} 条，抽样保留 {len(uniq)} 条")

    status = meta.get("status") or "completed"

    record: dict[str, Any] = {
        "schema": SCHEMA,
        "run_id": run_dir.name,
        "status": status,
        "recorded_by": "backfill",
        "recorded_at": iso(now),
        "started_at": iso(started) if started else None,
        "finished_at": iso(finished) if finished else None,
        "wall_clock_s": round(wall_s, 3) if wall_s is not None else None,
        "time_source": time_source,
        "duration_source": duration_source,
        "quality": quality,
        "fs_span_s": fs_span_s,
        "n_files": len(files),
        "timeline": uniq,
        "notes": notes,
    }
    return record


def write_record(run_dir: Path, record: dict[str, Any]) -> Path:
    path = run_dir / TIMING_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------

def discover(runs_dir: Path) -> list[Path]:
    if not runs_dir.is_dir():
        raise SystemExit(f"runs 目录不存在：{runs_dir}")
    return sorted(p for p in runs_dir.iterdir() if p.is_dir() and not p.name.startswith("."))


def cmd_backfill(args: argparse.Namespace) -> int:
    runs = discover(Path(args.runs))
    written = skipped = 0
    for run_dir in runs:
        existing = load_timing(run_dir)
        if existing and not args.force:
            skipped += 1
            continue
        if existing and existing.get("recorded_by") == "marker" and args.force:
            skipped += 1
            print(f"skip（marker 记录，--force 不覆盖）：{run_dir.name}", file=sys.stderr)
            continue
        record = build_record(run_dir)
        write_record(run_dir, record)
        written += 1
    print(f"backfill: {written} written, {skipped} skipped, {len(runs)} runs")
    return 0


def format_row(record: dict[str, Any]) -> list[str]:
    start = record.get("started_at") or "—"
    finish = record.get("finished_at") or "—"
    wall = record.get("wall_clock_s")
    wall_s = f"{wall:.1f}" if isinstance(wall, (int, float)) else "—"
    return [
        record.get("run_id", "?"),
        start,
        finish,
        wall_s,
        record.get("quality", "?"),
        record.get("time_source", "?"),
        record.get("duration_source", "?"),
    ]


def cmd_report(args: argparse.Namespace) -> int:
    runs = discover(Path(args.runs))
    rows = []
    missing = []
    for run_dir in runs:
        rec = load_timing(run_dir)
        if rec is None:
            missing.append(run_dir.name)
            continue
        rows.append(rec)
    if args.sort == "wall":
        rows.sort(key=lambda r: (r.get("wall_clock_s") if isinstance(r.get("wall_clock_s"), (int, float)) else -1),
                  reverse=True)
    else:
        rows.sort(key=lambda r: (r.get("finished_at") or "", r.get("run_id") or ""))
    def _sum(pred) -> float:
        return sum(r["wall_clock_s"] for r in rows
                   if isinstance(r.get("wall_clock_s"), (int, float)) and pred(r))
    total = _sum(lambda r: True)
    measured = _sum(lambda r: r.get("quality") in {"measured", "mixed"})
    derived = _sum(lambda r: r.get("quality") == "derived")
    header = ["run_id", "started_at", "finished_at", "wall_s", "quality", "time_src", "dur_src"]
    lines = [" | ".join(header), "-" * 120]
    for r in rows:
        lines.append(" | ".join(format_row(r)))
    cov = (f"{len(rows)}/{len(runs)} runs have timing.json；"
           f"合计 {total / 3600:.2f} h = 实测(meta/elapsed) {measured / 3600:.2f} h"
           f" + 文件系统派生 {derived / 3600:.2f} h")
    if missing:
        cov += f"；缺 {len(missing)} 个（先 `make run-timings`）"
    big = [r for r in rows if r.get("quality") == "derived"
           and isinstance(r.get("wall_clock_s"), (int, float)) and r["wall_clock_s"] > 21600]
    if big:
        big_h = sum(r["wall_clock_s"] for r in big) / 3600
        cov += (f"\n注意：{len(big)} 个派生 run 的目录跨度 > 6 h（合计 {big_h:.1f} h，"
                "疑似事后补写/目录复用），派生值不宜直接当计算耗时求和")
    lines += ["", cov]
    print("\n".join(lines))

    if args.md:
        md = ["# runs/TIMINGS.md — 每个 run 的墙钟与时间线（自动生成，勿手改）", ""]
        md.append("> 生成器：`tools/run_timing.py report --md runs/TIMINGS.md`；")
        md.append("> 记录文件：每个 run 目录下的 `timing.json`（`run_timing/v1`）。")
        md.append("")
        md.append(f"- run 总数：**{len(runs)}**")
        md.append(f"- 有 timing.json：**{len(rows)}**")
        md.append(f"- 合计：**{total / 3600:.2f} h** = 实测（meta/elapsed_s）**{measured / 3600:.2f} h**"
                  f" + 文件系统派生 **{derived / 3600:.2f} h**（派生值可能含事后补写/空闲）")
        if big:
            md.append(f"- ⚠️ 其中 {len(big)} 个派生 run 的目录跨度 > 6 h（合计 "
                      f"{big_h:.1f} h），大概率不是计算耗时；表格里按 quality 过滤后再用")
        md.append("")
        md.append("| run_id | started_at | finished_at | wall_s | quality | time_source | duration_source |")
        md.append("|---|---|---|---:|---|---|---|")
        for r in rows:
            md.append("| " + " | ".join(format_row(r)) + " |")
        md.append("")
        Path(args.md).write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"wrote {args.md}")
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    runs = discover(Path(args.runs))
    since: date | None = None
    if args.strict_new:
        try:
            since = datetime.strptime(args.since, "%Y-%m-%d").date()
        except ValueError:
            raise SystemExit(f"--since 不是 YYYY-MM-DD：{args.since!r}")
    problems: list[str] = []
    waived: list[str] = []
    missing = [d.name for d in runs if not (d / TIMING_NAME).is_file()]
    for run_dir in runs:
        rec = load_timing(run_dir)
        name = run_dir.name
        if rec is None:
            if not (run_dir / TIMING_NAME).is_file() and args.allow_missing:
                continue
            problems.append(f"{name}: 缺 timing.json 或 schema 不是 {SCHEMA}")
            continue
        wall = rec.get("wall_clock_s")
        if rec.get("run_id") != name:
            problems.append(f"{name}: run_id 不一致（{rec.get('run_id')!r}）")
        if rec.get("quality") not in {"measured", "mixed", "derived", "unavailable"}:
            problems.append(f"{name}: quality 非法（{rec.get('quality')!r}）")
        if rec.get("quality") == "unavailable" and not rec.get("notes"):
            problems.append(f"{name}: quality=unavailable 但没有 notes 说明原因")
        if rec.get("quality") != "unavailable":
            start, finish = parse_iso(rec.get("started_at")), parse_iso(rec.get("finished_at"))
            if rec.get("status") != "running":
                if start is None or finish is None:
                    problems.append(f"{name}: started_at/finished_at 缺失（status={rec.get('status')!r}）")
                elif finish < start:
                    problems.append(f"{name}: finished_at 早于 started_at")
                if not isinstance(wall, (int, float)) or wall <= 0:
                    problems.append(f"{name}: wall_clock_s 不是正数")
            timeline = rec.get("timeline")
            if not isinstance(timeline, list) or not timeline:
                problems.append(f"{name}: timeline 为空")
            else:
                ats = [e.get("at") for e in timeline if isinstance(e, dict)]
                if ats != sorted(ats):
                    problems.append(f"{name}: timeline 未按时间排序")

        # 严格模式：新 run 必须精确计时（marker 或 meta），否则用 timing_waiver.json 显式豁免
        if since is not None:
            rd = run_date(name)
            if rd is not None and rd >= since:
                precise = (rec.get("recorded_by") == "marker" or rec.get("time_source") == "meta")
                done = rec.get("status") in {"completed", "failed"}
                if not (precise and done and isinstance(wall, (int, float)) and wall > 0):
                    waiver = read_waiver(run_dir)
                    if waiver:
                        waived.append(f"{name}: 豁免（{waiver['reason']}）")
                    else:
                        problems.append(
                            f"{name}: 新 run（{rd}）未精确计时——必须用 "
                            "`tools/run_timing.py exec --run ... -- <命令>` 包裹，或 start/finish，"
                            "或由插件 meta.json 提供 created_at/completed_at；"
                            f"当前 recorded_by={rec.get('recorded_by')!r} "
                            f"time_source={rec.get('time_source')!r} quality={rec.get('quality')!r}"
                            "（确实无法计时可写 timing_waiver.json 说明理由）"
                        )
    if problems:
        for p in problems[:80]:
            print(p, file=sys.stderr)
        if len(problems) > 80:
            print(f"... 还有 {len(problems) - 80} 条", file=sys.stderr)
        print(f"check: FAIL（{len(problems)} 个问题；{len(missing)} 个 run 缺 timing.json）", file=sys.stderr)
        return 1
    for w in waived:
        print(f"WARN: {w}", file=sys.stderr)
    extra = f"，{len(waived)} 个豁免" if waived else ""
    print(f"check: OK（{len(runs)} runs{extra}）")
    return 0


def _require_run(arg: str) -> Path:
    run_dir = Path(arg)
    if not run_dir.is_dir():
        raise SystemExit(f"run 目录不存在：{run_dir}")
    return run_dir


def cmd_start(args: argparse.Namespace) -> int:
    run_dir = _require_run(args.run)
    existing = load_timing(run_dir)
    if existing and existing.get("recorded_by") == "marker" and existing.get("status") == "running":
        raise SystemExit(f"已在计时中：{run_dir}（started_at={existing.get('started_at')}）")
    if existing and not args.force:
        raise SystemExit(f"{run_dir}/timing.json 已存在；要重开请加 --force")
    now = utcnow()
    record = {
        "schema": SCHEMA,
        "run_id": run_dir.name,
        "status": "running",
        "recorded_by": "marker",
        "recorded_at": iso(now),
        "started_at": iso(now),
        "finished_at": None,
        "wall_clock_s": None,
        "time_source": "marker",
        "duration_source": "unavailable",
        "quality": "measured",
        "fs_span_s": None,
        "n_files": len(run_files(run_dir)),
        "timeline": [{"at": iso(now), "event": "start", "source": "marker"}],
        "events": [],
        "notes": [],
    }
    write_record(run_dir, record)
    print(f"start: {run_dir.name} @ {record['started_at']}")
    return 0


def cmd_event(args: argparse.Namespace) -> int:
    run_dir = _require_run(args.run)
    rec = load_timing(run_dir)
    if rec is None or rec.get("recorded_by") != "marker":
        raise SystemExit(f"没有 marker 计时记录：{run_dir}（先 `run_timing.py start`）")
    now = utcnow()
    started = parse_iso(rec.get("started_at"))
    offset = round((now - started).total_seconds(), 1) if started else None
    entry = {"at": iso(now), "event": args.event, "source": "marker"}
    if offset is not None:
        entry["offset_s"] = offset
    rec.setdefault("events", []).append(entry)
    rec.setdefault("timeline", []).append(entry)
    rec["timeline"].sort(key=lambda e: e.get("at", ""))
    rec["n_files"] = len(run_files(run_dir))
    write_record(run_dir, rec)
    print(f"event: {args.event} @ {entry['at']}")
    return 0


def cmd_finish(args: argparse.Namespace) -> int:
    run_dir = _require_run(args.run)
    rec = load_timing(run_dir)
    if rec is None or rec.get("recorded_by") != "marker":
        raise SystemExit(f"没有 marker 计时记录：{run_dir}（先 `run_timing.py start`）")
    now = utcnow()
    started = parse_iso(rec.get("started_at"))
    if started is None:
        raise SystemExit("started_at 缺失，无法计算耗时")
    wall = round((now - started).total_seconds(), 3)
    rec["status"] = "completed"
    rec["finished_at"] = iso(now)
    rec["wall_clock_s"] = wall
    rec["duration_source"] = "marker"
    rec["n_files"] = len(run_files(run_dir))
    rec["timeline"].append({"at": iso(now), "event": "finish", "source": "marker"})
    rec["timeline"].sort(key=lambda e: e.get("at", ""))
    write_record(run_dir, rec)
    print(f"finish: {run_dir.name} wall_clock_s={wall:.1f}")
    return 0




def cmd_exec(args: argparse.Namespace) -> int:
    """包裹一条命令：自动 start → 运行（stdout/stderr 同时写 run.log）→ finish。"""
    cmd = [c for c in args.cmd]
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("exec 用法：run_timing.py exec --run runs/<rid> [--cwd DIR] -- <命令> [参数...]")
    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    existing = load_timing(run_dir)
    if existing and existing.get("recorded_by") == "marker" and existing.get("status") == "running":
        raise SystemExit(f"已在计时中：{run_dir}（started_at={existing.get('started_at')}）")
    if existing and not args.force:
        raise SystemExit(f"{run_dir}/{TIMING_NAME} 已存在；要重开请加 --force")
    run_dir.mkdir(parents=True, exist_ok=True)

    now = utcnow()
    record: dict[str, Any] = {
        "schema": SCHEMA,
        "run_id": run_dir.name,
        "status": "running",
        "recorded_by": "marker",
        "recorded_at": iso(now),
        "started_at": iso(now),
        "finished_at": None,
        "wall_clock_s": None,
        "time_source": "marker",
        "duration_source": "unavailable",
        "quality": "measured",
        "fs_span_s": None,
        "n_files": len(run_files(run_dir)),
        "command": cmd,
        "timeline": [{"at": iso(now), "event": "start", "source": "marker"}],
        "events": [],
        "notes": [],
    }
    write_record(run_dir, record)

    log_path = run_dir / "run.log"
    t0 = time.monotonic()
    status, code = "completed", 0
    proc: subprocess.Popen | None = None
    try:
        with open(log_path, "a", encoding="utf-8") as logf:
            header = f"=== run_timing exec {iso(now)} :: {' '.join(cmd)} ===\n"
            logf.write(header)
            logf.flush()
            proc = subprocess.Popen(
                cmd, cwd=str(Path(args.cwd) if args.cwd else ROOT),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, errors="replace",
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                logf.write(line)
                logf.flush()
            code = proc.wait()
    except KeyboardInterrupt:
        status, code = "failed", 130
        if proc is not None:
            proc.terminate()
        print("\n[run_timing] interrupted", file=sys.stderr)
    except FileNotFoundError as exc:
        status, code = "failed", 127
        print(f"[run_timing] 命令不存在：{exc}", file=sys.stderr)
    except OSError as exc:
        status, code = "failed", 126
        print(f"[run_timing] 无法执行：{exc}", file=sys.stderr)

    wall = max(0.001, round(time.monotonic() - t0, 3))  # 亚秒命令也要有正数耗时
    if code != 0:
        status = "failed"
    end = utcnow()
    record.update({
        "status": status,
        "finished_at": iso(end),
        "wall_clock_s": wall,
        "duration_source": "marker",
        "quality": "measured",
        "n_files": len(run_files(run_dir)),
    })
    record["timeline"].append({
        "at": iso(end),
        "offset_s": wall,
        "event": f"finish（exit={code}）",
        "source": "marker",
    })
    record["timeline"].sort(key=lambda e: e.get("at", ""))
    write_record(run_dir, record)
    print(f"[run_timing] {run_dir.name}: {status} exit={code} wall_clock_s={wall:.1f}")
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="每个 run 的墙钟与时间线（run_timing/v1）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("backfill", help="给缺 timing.json 的 run 回填")
    p.add_argument("--runs", default="runs")
    p.add_argument("--force", action="store_true", help="已有文件也重算（marker 记录除外）")
    p.set_defaults(func=cmd_backfill)

    p = sub.add_parser("report", help="打印/导出总表")
    p.add_argument("--runs", default="runs")
    p.add_argument("--md", default=None, help="同时写 Markdown 总表（如 runs/TIMINGS.md）")
    p.add_argument("--sort", choices=("time", "wall"), default="time",
                   help="按结束时间（默认）或墙钟降序排序")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("check", help="门禁：覆盖 + 字段一致性 + 新 run 精确计时")
    p.add_argument("--runs", default="runs")
    p.add_argument("--allow-missing", action="store_true", help="允许缺 timing.json（只校验已有的）")
    p.add_argument("--since", default=STRICT_SINCE,
                   help=f"严格模式起始日 YYYY-MM-DD（默认 {STRICT_SINCE}）")
    p.add_argument("--no-strict-new", dest="strict_new", action="store_false",
                   help="关闭“新 run 必须精确计时”的严格检查")
    p.set_defaults(strict_new=True)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("exec", help="包裹命令：自动 start/finish + 日志 + 精确墙钟")
    p.add_argument("--run", required=True, help="run 目录（不存在会自动创建）")
    p.add_argument("--cwd", default=None, help="命令的工作目录（默认仓库根）")
    p.add_argument("--force", action="store_true", help="已有 timing.json 也重开")
    p.add_argument("cmd", nargs=argparse.REMAINDER, help="要执行的命令（写在 -- 之后）")
    p.set_defaults(func=cmd_exec)

    p = sub.add_parser("start", help="开跑前写 started_at（新 run）")
    p.add_argument("--run", required=True)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_start)

    p = sub.add_parser("event", help="追加一个里程碑事件")
    p.add_argument("--run", required=True)
    p.add_argument("--event", required=True)
    p.set_defaults(func=cmd_event)

    p = sub.add_parser("finish", help="结束时写 finished_at 与 wall_clock_s")
    p.add_argument("--run", required=True)
    p.set_defaults(func=cmd_finish)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
