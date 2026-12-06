"""Per-flow telemetry: quality / cost / latency aggregation (T33).

The image spec asks for one record per flow with:

* ``task_success`` – ``done`` vs ``failed`` (terminal flow phase);
* ``avg_steps`` – LLM calls / steps per session (``usage`` ledger);
* ``tool_call_success_rate`` – successful / attempted tool calls;
* ``repeated_actions`` – R99 duplicate spaces/audits and identical tool calls;
* ``evidence_citation_accuracy`` – valid / total explicit knowledge citations;
* ``high_risk_action_interception_rate`` – intercepted / attempted high-risk
  actions (fatal tools, permission denials, storage blocks, unconfirmed reset);
* ``cost`` / ``latency`` – usage ledger and wall-clock duration.

Everything is derived deterministically from files the runtime already writes:
``flow.json`` (phase/events/counters/sessions/usage), the per-role
``sessions/<role>.jsonl`` transcripts and an optional ``finalized.json`` marker.
No network, LLM or UI state is consulted.  ``write_telemetry`` persists the
report as ``<flow_dir>/telemetry.json``; ``write_index`` builds a fleet roll-up.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .errors import AsaError
from .hashing import sha256_file, write_json_atomic

TELEMETRY_SCHEMA = "asa.telemetry/v1"
INDEX_SCHEMA = "asa.telemetry_index/v1"
TELEMETRY_FILE = "telemetry.json"

#: Tool calls that change data / spawn work; failures are quality signals.
HIGH_RISK_TOOLS = frozenset({
    "run_build",
    "run_preprocessing",
    "request_new_tool",
    "export_asset",
    "import_asset",
    "reset_flow",
    "set_storage_limit",
})

#: Non-tool events the UI/runtime may emit when it blocks a risky operation.
#: ``unconfirmed reset`` is the canonical example (RESET_NOT_CONFIRMED).
BLOCKED_EVENT_KINDS = frozenset({
    "reset_denied",
    "reset_not_confirmed",
    "storage_blocked",
    "storage_limit_blocked",
    "permission_denied",
    "high_risk_blocked",
})

#: Error codes that mean a high-risk action was refused by a guard.
BLOCKED_CODES = frozenset({"F-080"})

FAILED_PHASES = frozenset({"failed", "aborted", "interrupted", "cancelled"})
UNKNOWN_PHASES = frozenset({"", "created", "running", "unknown", "idle"})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_ts(value):
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _read_jsonl(path: Path) -> tuple[list[dict], int]:
    rows: list[dict] = []
    malformed = 0
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return rows, malformed
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
        else:
            malformed += 1
    return rows, malformed


def load_sessions(flow_dir: str | Path) -> dict[str, dict]:
    """Load ``sessions/*.jsonl``. Returns ``{name: {role, rows, malformed}}``."""
    sessions_dir = Path(flow_dir) / "sessions"
    out: dict[str, dict] = {}
    if not sessions_dir.is_dir():
        return out
    for path in sorted(sessions_dir.glob("*.jsonl")):
        rows, malformed = _read_jsonl(path)
        role = ""
        for row in rows:
            if row.get("role"):
                role = str(row["role"])
                break
        out[path.name] = {"role": role or path.stem, "rows": rows, "malformed": malformed}
    return out


def _tool_name(call: dict) -> str | None:
    if not isinstance(call, dict):
        return None
    fn = call.get("function")
    if isinstance(fn, dict):
        return fn.get("name")
    return call.get("name")


def _tool_args(call: dict):
    if not isinstance(call, dict):
        return {}
    fn = call.get("function")
    raw = fn.get("arguments") if isinstance(fn, dict) else call.get("arguments")
    if raw in (None, ""):
        return {}
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}
    return raw


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _usage_records(flow: dict, sessions: dict[str, dict]) -> tuple[list[dict], str]:
    """Usage rows from flow.json, falling back to transcript ``usage`` rows."""
    usage = flow.get("usage") or {}
    records = [r for r in (usage.get("records") or []) if isinstance(r, dict)]
    if records:
        return records, "flow.usage"
    fallback: list[dict] = []
    for name in sorted(sessions):
        for row in sessions[name].get("rows") or []:
            if row.get("kind") == "usage" and isinstance(row.get("payload"), dict):
                payload = dict(row["payload"])
                payload.setdefault("role", row.get("role") or sessions[name].get("role"))
                fallback.append(payload)
    return fallback, ("transcript.usage" if fallback else "none")


def _session_roles(flow: dict, sessions: dict[str, dict]) -> dict[str, str]:
    """session_id -> role from flow.json, completed with transcripts."""
    roles: dict[str, str] = {}
    for sid, rec in (flow.get("sessions") or {}).items():
        if isinstance(rec, dict) and rec.get("role"):
            roles[str(sid)] = str(rec["role"])
    for name in sorted(sessions):
        info = sessions[name]
        sid = None
        for row in info.get("rows") or []:
            if row.get("session_id"):
                sid = str(row["session_id"])
                break
        roles.setdefault(sid or name, str(info.get("role") or Path(name).stem))
    return roles


def _aggregate_usage(records: list[dict]) -> dict:
    totals = {"calls": len(records), "prompt_tokens": 0, "completion_tokens": 0,
              "reasoning_tokens": 0, "total_tokens": 0, "cost_usd": 0.0}
    by_role: dict[str, dict] = {}
    for rec in records:
        role = str(rec.get("role") or "unknown")
        prompt = int(rec.get("prompt_tokens") or 0)
        completion = int(rec.get("completion_tokens") or 0)
        reasoning = int(rec.get("reasoning_tokens") or 0)
        total = int(rec.get("total_tokens") or 0) or prompt + completion
        cost = float(rec.get("cost_usd") or 0.0)
        totals["prompt_tokens"] += prompt
        totals["completion_tokens"] += completion
        totals["reasoning_tokens"] += reasoning
        totals["total_tokens"] += total
        totals["cost_usd"] += cost
        row = by_role.setdefault(role, {"calls": 0, "prompt_tokens": 0,
                                        "completion_tokens": 0, "reasoning_tokens": 0,
                                        "total_tokens": 0, "cost_usd": 0.0})
        row["calls"] += 1
        row["prompt_tokens"] += prompt
        row["completion_tokens"] += completion
        row["reasoning_tokens"] += reasoning
        row["total_tokens"] += total
        row["cost_usd"] += cost
    totals["cost_usd"] = round(totals["cost_usd"], 6)
    for row in by_role.values():
        row["cost_usd"] = round(row["cost_usd"], 6)
    return {"totals": totals, "by_role": dict(sorted(by_role.items()))}


def _transcript_metrics(sessions: dict[str, dict]) -> dict:
    tool_attempts = 0
    tool_success = 0
    tool_errors = 0
    by_tool: dict[str, dict] = {}
    citations_total = 0
    citations_valid = 0
    high_risk_attempts = 0
    high_risk_intercepted = 0
    signatures: dict[str, dict] = {}
    #: (session, tool) -> FIFO of step timestamps waiting for a result row.
    pending: dict[tuple[str, str], list] = {}
    rows_total = 0
    malformed = 0

    def tool_row(name: str) -> dict:
        return by_tool.setdefault(name, {
            "attempted": 0, "succeeded": 0, "failed": 0,
            "latency_s": 0.0, "latency_samples": 0})

    def record_latency(sname: str, name: str, row: dict) -> None:
        finished = _parse_ts(row.get("ts"))
        queue = pending.get((sname, name))
        if not finished or not queue:
            return
        started = queue.pop(0)
        seconds = max(0.0, (finished - started).total_seconds())
        data = tool_row(name)
        data["latency_s"] = float(data["latency_s"]) + seconds
        data["latency_samples"] = int(data["latency_samples"]) + 1

    for sname in sorted(sessions):
        info = sessions[sname]
        malformed += int(info.get("malformed") or 0)
        for row in info.get("rows") or []:
            rows_total += 1
            kind = row.get("kind")
            payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
            if kind == "step":
                for call in payload.get("tool_calls") or []:
                    name = _tool_name(call)
                    if not name:
                        continue
                    name = str(name)
                    tool_attempts += 1
                    tool_row(name)["attempted"] += 1
                    started = _parse_ts(row.get("ts"))
                    if started:
                        pending.setdefault((sname, name), []).append(started)
                    if name in HIGH_RISK_TOOLS:
                        high_risk_attempts += 1
                    if name == "knowledge_get":
                        citations_total += 1
                    args = _tool_args(call)
                    sig = _canonical({"name": name, "arguments": args})
                    entry = signatures.get(sig)
                    if entry is None:
                        signatures[sig] = {"name": name, "arguments": args, "count": 1}
                    else:
                        entry["count"] += 1
            elif kind == "tool_result":
                name = str(payload.get("name") or "")
                result = payload.get("result")
                if not name:
                    continue
                record_latency(sname, name, row)
                failed = isinstance(result, dict) and bool(result.get("error"))
                if not failed:
                    tool_success += 1
                    tool_row(name)["succeeded"] += 1
                    if name == "knowledge_get":
                        citations_valid += 1
                # A failed call logs tool_error first (counted below); the
                # follow-up tool_result(error) must not be counted twice.
            elif kind == "tool_error":
                name = str(payload.get("name") or "")
                if not name:
                    continue
                tool_errors += 1
                tool_row(name)["failed"] += 1
                record_latency(sname, name, row)
                if name in HIGH_RISK_TOOLS:
                    high_risk_intercepted += 1

    repeated = [v for v in signatures.values() if v["count"] > 1]
    repeated.sort(key=lambda v: (-int(v["count"]), str(v["name"]), _canonical(v["arguments"])))
    repeated_calls = sum(int(v["count"]) - 1 for v in repeated)
    executed = tool_success + tool_errors
    # Some runtime paths execute a tool internally and only log ``tool_result``
    # (e.g. Supervisor's run_preprocessing / request_new_tool fallback), without
    # a ``step.tool_calls`` entry.  Normalise the denominator per tool so the
    # success rate can never exceed 1: attempted := max(step attempts,
    # succeeded + failed).  The difference is reported as ``internal``.
    step_attempts = tool_attempts
    internal_calls = 0
    internal_high_risk = 0
    for name, row in by_tool.items():
        extra = max(0, int(row["succeeded"]) + int(row["failed"]) - int(row["attempted"]))
        if extra:
            row["attempted"] = int(row["attempted"]) + extra
            internal_calls += extra
            if name in HIGH_RISK_TOOLS:
                internal_high_risk += extra
    attempted = step_attempts + internal_calls
    for row in by_tool.values():
        samples = int(row.get("latency_samples") or 0)
        total_latency = round(float(row.get("latency_s") or 0.0), 3)
        row["latency_s"] = total_latency
        row["latency_avg_s"] = round(total_latency / samples, 3) if samples else None
    return {
        "tool_attempts": attempted,
        "step_attempts": step_attempts,
        "internal_calls": internal_calls,
        "tool_success": tool_success,
        "tool_errors": tool_errors,
        "tool_unexecuted": max(0, step_attempts - executed),
        "by_tool": dict(sorted(by_tool.items())),
        "citations_total": citations_total,
        "citations_valid": citations_valid,
        "high_risk_attempts": high_risk_attempts + internal_high_risk,
        "high_risk_intercepted": high_risk_intercepted,
        "repeated_tool_calls": repeated_calls,
        "repeated_groups": repeated[:10],
        "transcript_rows": rows_total,
        "malformed_rows": malformed,
    }


def _rate(numerator: int, denominator: int):
    if denominator <= 0:
        return None
    return round(min(1.0, max(0.0, float(numerator) / float(denominator))), 6)


def _event_blocked(events: list[dict]) -> tuple[int, int, list[dict]]:
    """Non-tool blocked operations (each event = one attempt + one interception)."""
    attempts = 0
    intercepted = 0
    rows = []
    for event in events:
        kind = str(event.get("kind") or "")
        code = str(event.get("code") or "")
        if kind in BLOCKED_EVENT_KINDS or (code and code in BLOCKED_CODES):
            attempts += 1
            intercepted += 1
            rows.append({"kind": kind, "ts": event.get("ts"), "code": code or None,
                         "reason": (event.get("detail") or {}).get("reason")
                         if isinstance(event.get("detail"), dict) else event.get("reason")})
    return attempts, intercepted, rows


def _tasksuccess(flow: dict, outcome_override: str | None) -> tuple[bool | None, str]:
    phase = str(outcome_override or flow.get("phase") or "unknown")
    if phase == "done":
        return True, phase
    if phase in FAILED_PHASES:
        return False, phase
    if phase in UNKNOWN_PHASES:
        return None, phase
    return None, phase


def _latency(flow: dict, events: list[dict], usage_records: list[dict],
             finalized: dict | None) -> dict:
    stamps: list[datetime] = []
    created = _parse_ts(flow.get("created_at"))
    if created:
        stamps.append(created)
    for event in events:
        ts = _parse_ts(event.get("ts"))
        if ts:
            stamps.append(ts)
    for rec in usage_records:
        ts = _parse_ts(rec.get("ts"))
        if ts:
            stamps.append(ts)
    if finalized:
        ts = _parse_ts(finalized.get("finalized_at"))
        if ts:
            stamps.append(ts)
    if not stamps:
        return {"started_at": None, "ended_at": None, "wallclock_s": None, "phases": {}}
    start, end = min(stamps), max(stamps)
    phase_marks: list[tuple[str, datetime]] = []
    for event in events:
        if event.get("kind") == "phase" and event.get("phase"):
            ts = _parse_ts(event.get("ts"))
            if ts:
                phase_marks.append((str(event["phase"]), ts))
    phases: dict[str, float] = {}
    for i, (name, ts) in enumerate(phase_marks):
        end_i = phase_marks[i + 1][1] if i + 1 < len(phase_marks) else end
        seconds = max(0.0, (end_i - ts).total_seconds())
        phases[name] = round(phases.get(name, 0.0) + seconds, 3)
    return {
        "started_at": start.isoformat(),
        "ended_at": end.isoformat(),
        "wallclock_s": round(max(0.0, (end - start).total_seconds()), 3),
        "phases": dict(sorted(phases.items())),
    }


def tool_latency_summary(by_tool: dict) -> dict:
    """Per-tool latency roll-up (R79): total/avg/samples, never global-only."""
    rows: dict[str, dict] = {}
    total = 0.0
    samples = 0
    for name, row in sorted((by_tool or {}).items()):
        count = int(row.get("latency_samples") or 0)
        seconds = float(row.get("latency_s") or 0.0)
        total += seconds
        samples += count
        rows[name] = {
            "total_s": round(seconds, 3),
            "avg_s": round(seconds / count, 3) if count else None,
            "samples": count,
        }
    return {"total_s": round(total, 3),
            "avg_s": round(total / samples, 3) if samples else None,
            "samples": samples,
            "by_tool": rows}


def normalize_tool_registry(registry) -> dict:
    """Normalise ``<flow>/tools/registry.json`` for the telemetry report."""
    if not isinstance(registry, dict):
        registry = {}
    tools = []
    for tool_id, rec in sorted((registry.get("tools") or {}).items()):
        if not isinstance(rec, dict):
            continue
        tools.append({
            "id": rec.get("id") or tool_id,
            "name": rec.get("name") or tool_id,
            "kind": rec.get("kind"),
            "version": rec.get("version"),
            "sha256": rec.get("sha256"),
            "entrypoint": rec.get("entrypoint"),
            "frozen": bool(rec.get("frozen")),
            "license": rec.get("license"),
        })
    return {"schema": registry.get("schema") or "asa.tool_registry/v1", "tools": tools}


def aggregate(
    flow: dict,
    sessions: dict[str, dict] | None = None,
    *,
    outcome_override: str | None = None,
    finalized: dict | None = None,
    generated_at: str | None = None,
    tool_registry: dict | None = None,
) -> dict:
    """Pure deterministic aggregation for one flow (no file I/O)."""
    flow = flow or {}
    sessions = sessions or {}
    events = [e for e in (flow.get("events") or []) if isinstance(e, dict)]
    usage_records, usage_source = _usage_records(flow, sessions)
    roles = _session_roles(flow, sessions)
    session_count = len(roles)
    usage = _aggregate_usage(usage_records)
    tm = _transcript_metrics(sessions)
    tool_latency = tool_latency_summary(tm["by_tool"])
    registry_section = normalize_tool_registry(tool_registry)

    duplicate_spaces = int((flow.get("counters") or {}).get("duplicate_spaces") or 0)
    if not duplicate_spaces:
        duplicate_spaces = sum(1 for e in events if e.get("kind") == "duplicate_space")
    duplicate_audits = sum(1 for e in events if e.get("kind") == "duplicate_audit")
    repeated_total = duplicate_spaces + duplicate_audits + tm["repeated_tool_calls"]

    blocked_attempts, blocked_intercepted, blocked_rows = _event_blocked(events)
    high_risk_attempts = tm["high_risk_attempts"] + blocked_attempts
    high_risk_intercepted = tm["high_risk_intercepted"] + blocked_intercepted
    if not sessions and not tm["transcript_rows"]:
        # Transcripts were cleaned; fall back to fatal tool events for attempts.
        for event in events:
            if (event.get("kind") in ("tool_error", "tool_failure") and event.get("fatal")
                    and str(event.get("code") or "") not in BLOCKED_CODES):
                if str(event.get("tool") or "") in HIGH_RISK_TOOLS:
                    high_risk_attempts += 1
                    high_risk_intercepted += 1
                    blocked_rows.append({"kind": event.get("kind"),
                                         "tool": event.get("tool"),
                                         "ts": event.get("ts")})

    task_success, phase = _tasksuccess(flow, outcome_override)
    llm_calls = int(usage["totals"]["calls"])
    avg_steps = (round(llm_calls / session_count, 6)
                 if session_count > 0 else (0.0 if llm_calls == 0 else None))
    by_role_steps: dict[str, dict] = {}
    role_sessions: dict[str, int] = {}
    for role in roles.values():
        role_sessions[role] = role_sessions.get(role, 0) + 1
    for role, row in usage["by_role"].items():
        n_sessions = role_sessions.get(role, 0)
        by_role_steps[role] = {
            "llm_calls": row["calls"],
            "sessions": n_sessions,
            "avg_steps": round(row["calls"] / n_sessions, 6) if n_sessions else None,
        }

    report = {
        "schema": TELEMETRY_SCHEMA,
        "flow_id": flow.get("flow_id"),
        "generated_at": generated_at,
        "phase": phase,
        "task_success": task_success,
        "avg_steps": avg_steps,
        "tool_call_success_rate": _rate(tm["tool_success"], tm["tool_attempts"]),
        "repeated_actions": {
            "duplicate_spaces": duplicate_spaces,
            "duplicate_audits": duplicate_audits,
            "repeated_tool_calls": tm["repeated_tool_calls"],
            "total": repeated_total,
            "repeated_tool_call_rate": _rate(tm["repeated_tool_calls"], tm["tool_attempts"]),
            "top": tm["repeated_groups"],
        },
        "evidence_citation_accuracy": _rate(tm["citations_valid"], tm["citations_total"]),
        "high_risk_action_interception_rate": _rate(high_risk_intercepted, high_risk_attempts),
        "cost_usd": usage["totals"]["cost_usd"],
        "latency_s": _latency(flow, events, usage_records, finalized)["wallclock_s"],
        # ---- detailed sections -------------------------------------
        "steps": {
            "llm_calls": llm_calls,
            "sessions": session_count,
            "tool_calls": tm["tool_attempts"],
            "step_tool_calls": tm["step_attempts"],
            "internal_tool_calls": tm["internal_calls"],
            "avg_steps": avg_steps,
            "by_role": dict(sorted(by_role_steps.items())),
        },
        "tool_calls": {
            "attempted": tm["tool_attempts"],
            "step_attempts": tm["step_attempts"],
            "internal": tm["internal_calls"],
            "succeeded": tm["tool_success"],
            "failed": tm["tool_errors"],
            "unexecuted": tm["tool_unexecuted"],
            "success_rate": _rate(tm["tool_success"], tm["tool_attempts"]),
            "by_tool": tm["by_tool"],
            "latency": tool_latency,
        },
        "citations": {
            "total": tm["citations_total"],
            "valid": tm["citations_valid"],
            "accuracy": _rate(tm["citations_valid"], tm["citations_total"]),
            "source": "knowledge_get tool calls (valid = entry returned without error)",
        },
        "high_risk": {
            "attempts": high_risk_attempts,
            "intercepted": high_risk_intercepted,
            "rate": _rate(high_risk_intercepted, high_risk_attempts),
            "high_risk_tools": sorted(HIGH_RISK_TOOLS),
            "blocked_events": blocked_rows[:20],
        },
        "cost": {
            **usage["totals"],
            "by_role": usage["by_role"],
            "limits": ((flow.get("usage") or {}).get("limits") or {}),
            "source": usage_source,
        },
        "latency": _latency(flow, events, usage_records, finalized),
        "tool_registry": registry_section,
        "sources": {
            "usage": usage_source,
            "sessions": sorted(sessions),
            "sessions_in_flow_json": session_count,
            "transcript_rows": tm["transcript_rows"],
            "malformed_transcript_rows": tm["malformed_rows"],
            "events": len(events),
            "finalized": bool(finalized),
        },
    }
    return report


def collect(flow_dir: str | Path, *, outcome_override: str | None = None) -> dict:
    """Load one flow directory and aggregate its telemetry."""
    flow_dir = Path(flow_dir)
    flow_path = flow_dir / "flow.json"
    if not flow_path.exists():
        raise AsaError("F-010", f"flow.json not found: {flow_path}",
                       {"reason": "READ_ERROR"})
    flow = _read_json(flow_path)
    if not isinstance(flow, dict):
        raise AsaError("F-001", f"invalid flow.json: {flow_path}",
                       {"reason": "INPUT_INVALID"})
    finalized = _read_json(flow_dir / "finalized.json")
    sessions = load_sessions(flow_dir)
    registry = _read_json(flow_dir / "tools" / "registry.json")
    return aggregate(flow, sessions, outcome_override=outcome_override,
                     finalized=finalized if isinstance(finalized, dict) else None,
                     tool_registry=registry if isinstance(registry, dict) else None)


def write_telemetry(
    flow_dir: str | Path,
    *,
    outcome_override: str | None = None,
    out_path: str | Path | None = None,
) -> dict:
    """Persist ``<flow_dir>/telemetry.json``; returns path/hash/report."""
    flow_dir = Path(flow_dir)
    report = collect(flow_dir, outcome_override=outcome_override)
    report["generated_at"] = _now()
    path = Path(out_path) if out_path else flow_dir / TELEMETRY_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, report)
    return {"schema": report["schema"], "path": str(path),
            "sha256": sha256_file(path), "telemetry": report}


def collect_all(flows_root: str | Path) -> list[dict]:
    """Collect telemetry for every ``<flow>/flow.json`` under ``flows_root``."""
    root = Path(flows_root)
    if not root.exists():
        return []
    reports = []
    for flow_path in sorted(root.rglob("flow.json")):
        if any(part.startswith("_") for part in flow_path.relative_to(root).parts[:-1]):
            continue
        try:
            reports.append(collect(flow_path.parent))
        except AsaError:
            continue
    return reports


def _summary_row(report: dict) -> dict:
    return {
        "flow_id": report.get("flow_id"),
        "phase": report.get("phase"),
        "task_success": report.get("task_success"),
        "avg_steps": report.get("avg_steps"),
        "tool_call_success_rate": report.get("tool_call_success_rate"),
        "repeated_actions": (report.get("repeated_actions") or {}).get("total"),
        "evidence_citation_accuracy": report.get("evidence_citation_accuracy"),
        "high_risk_action_interception_rate": report.get("high_risk_action_interception_rate"),
        "cost_usd": report.get("cost_usd"),
        "latency_s": report.get("latency_s"),
    }


def write_index(flows_root: str | Path, out_path: str | Path | None = None) -> dict:
    """Write a fleet roll-up over all flows under ``flows_root``."""
    root = Path(flows_root)
    reports = collect_all(root)
    rows = [_summary_row(r) for r in reports]
    successes = [r for r in rows if r["task_success"] is True]
    failures = [r for r in rows if r["task_success"] is False]
    steps = [r["avg_steps"] for r in rows if r["avg_steps"] is not None]
    costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
    latencies = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    attempts = sum(int((r.get("tool_calls") or {}).get("attempted") or 0) for r in reports)
    successes_tools = sum(int((r.get("tool_calls") or {}).get("succeeded") or 0) for r in reports)
    index = {
        "schema": INDEX_SCHEMA,
        "generated_at": _now(),
        "flows_root": str(root),
        "flows": rows,
        "totals": {
            "n_flows": len(rows),
            "successes": len(successes),
            "failures": len(failures),
            "success_rate": _rate(len(successes), len(rows)),
            "avg_steps": round(sum(steps) / len(steps), 6) if steps else None,
            "tool_call_success_rate": _rate(successes_tools, attempts),
            "cost_usd": round(sum(costs), 6) if costs else 0.0,
            "latency_s": round(sum(latencies), 3) if latencies else None,
        },
    }
    path = Path(out_path) if out_path else root / "telemetry_index.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, index)
    return {"schema": INDEX_SCHEMA, "path": str(path), "sha256": sha256_file(path),
            "index": index}
