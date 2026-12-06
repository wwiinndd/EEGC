"""T33 telemetry: deterministic aggregation + boundaries + persistence.

Run as a script (no pytest dependency):
    ../.venv-analysis/bin/python tests/test_telemetry.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.errors import AsaError  # noqa: E402
from asa.core.finalize import FlowFinalizer  # noqa: E402
from asa.core.storage import StorageManager  # noqa: E402
from asa.core.telemetry import (  # noqa: E402
    HIGH_RISK_TOOLS,
    aggregate,
    collect,
    collect_all,
    load_sessions,
    write_index,
    write_telemetry,
)

T0 = "2026-12-01T10:00:00+00:00"
T1 = "2026-12-01T10:00:20+00:00"
T2 = "2026-12-01T10:00:45+00:00"
T3 = "2026-12-01T10:01:30+00:00"
T4 = "2026-12-01T10:02:30+00:00"


def _row(ts, role, sid, kind, payload):
    return {"ts": ts, "flow_id": "flow-telemetry", "session_id": sid,
            "role": role, "kind": kind, "payload": payload}


def _step(ts, role, sid, calls):
    return _row(ts, role, sid, "step", {
        "step": 0, "effort": "high", "content": None,
        "tool_calls": [
            {"id": f"call_{i}", "name": name, "arguments": json.dumps(args)}
            for i, (name, args) in enumerate(calls)
        ],
    })


def make_flow(root: Path) -> Path:
    flow_dir = root / "flow-telemetry"
    (flow_dir / "sessions").mkdir(parents=True, exist_ok=True)
    flow = {
        "schema": "asa.flow/v1",
        "flow_id": "flow-telemetry",
        "phase": "done",
        "created_at": T0,
        "counters": {"duplicate_spaces": 2, "duplicate_audits": 1, "builds": 1},
        "events": [
            {"ts": T0, "kind": "phase", "phase": "supervisor"},
            {"ts": T1, "kind": "phase", "phase": "analysis"},
            {"ts": T1, "kind": "duplicate_space", "reason": "same space hash"},
            {"ts": T2, "kind": "duplicate_audit", "space_hash": "abc"},
            {"ts": T3, "kind": "reset_not_confirmed"},
            {"ts": T4, "kind": "done", "asset": "assets/demo", "ba": 0.91},
        ],
        "sessions": {
            "s1": {"role": "supervisor", "state": "closed", "effort": "standard"},
            "s2": {"role": "analyst", "state": "closed", "effort": "standard"},
            "s3": {"role": "evidence", "state": "closed", "effort": "high"},
        },
        "usage": {
            "schema": "asa.usage/v1",
            "limits": {"max_tokens": 100000, "max_cost_usd": 1.0},
            "totals": {"calls": 5, "prompt_tokens": 900, "completion_tokens": 300,
                       "reasoning_tokens": 100, "total_tokens": 1200, "cost_usd": 0.0042},
            "by_role": {
                "supervisor": {"calls": 2, "prompt_tokens": 400, "completion_tokens": 150,
                               "reasoning_tokens": 20, "total_tokens": 550, "cost_usd": 0.002},
                "analyst": {"calls": 2, "prompt_tokens": 300, "completion_tokens": 100,
                            "reasoning_tokens": 80, "total_tokens": 400, "cost_usd": 0.0015},
                "evidence": {"calls": 1, "prompt_tokens": 200, "completion_tokens": 50,
                             "reasoning_tokens": 0, "total_tokens": 250, "cost_usd": 0.0007},
            },
            "records": [
                {"role": "supervisor", "total_tokens": 300, "cost_usd": 0.001, "ts": T0},
                {"role": "supervisor", "total_tokens": 250, "cost_usd": 0.001, "ts": T1},
                {"role": "analyst", "total_tokens": 200, "cost_usd": 0.0008, "ts": T1},
                {"role": "analyst", "total_tokens": 200, "cost_usd": 0.0007, "ts": T2},
                {"role": "evidence", "total_tokens": 250, "cost_usd": 0.0007, "ts": T3},
            ],
        },
    }
    (flow_dir / "flow.json").write_text(json.dumps(flow), encoding="utf-8")

    supervisor = [
        _step(T1, "supervisor", "s1", [
            ("knowledge_get", {"id": "R-1"}),
            ("run_build", {"round": 0}),
        ]),
        _row(T1, "supervisor", "s1", "tool_result",
             {"name": "knowledge_get", "result": {"id": "R-1", "statement": "x"}}),
        _row(T1, "supervisor", "s1", "tool_result",
             {"name": "run_build", "result": {"status": "ok", "ba": 0.91}}),
        _step(T2, "supervisor", "s1", [
            ("knowledge_get", {"id": "MISSING"}),
            ("run_preprocessing", {"plan": "x"}),
        ]),
        _row(T2, "supervisor", "s1", "tool_error",
             {"name": "knowledge_get", "result": {"error": "F-040"}}),
        _row(T2, "supervisor", "s1", "tool_error",
             {"name": "run_preprocessing", "result": {"error": "F-080", "fatal": True}}),
    ]
    analyst = [
        _step(T2, "analyst", "s2", [("run_build", {"round": 0})]),
        _row(T2, "analyst", "s2", "tool_result",
             {"name": "run_build", "result": {"status": "ok"}}),
        _step(T3, "analyst", "s2", [("knowledge_get", {"id": "R-2"})]),
        _row(T3, "analyst", "s2", "tool_result",
             {"name": "knowledge_get", "result": {"id": "R-2"}}),
        _step(T3, "analyst", "s2", [("web_search", {"query": "eeg"})]),
        _row(T3, "analyst", "s2", "tool_result",
             {"name": "web_search", "result": {"results": []}}),
        _row(T3, "analyst", "s2", "usage",
             {"role": "analyst", "total_tokens": 200, "cost_usd": 0.0007}),
        "not-json-line",
    ]
    evidence = [
        _row(T3, "evidence", "s3", "input", {"context": "audit"}),
        _row(T3, "evidence", "s3", "raw", '{"verdict":"pass","findings":[]}'),
    ]
    for name, rows in (("supervisor.jsonl", supervisor), ("analyst.jsonl", analyst),
                       ("evidence.jsonl", evidence)):
        lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
        (flow_dir / "sessions" / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return flow_dir


def assert_close(actual, expected, label):
    assert actual == expected, f"{label}: expected {expected!r}, got {actual!r}"


def test_full_aggregate(tmp: Path) -> None:
    flow_dir = make_flow(tmp)
    sessions = load_sessions(flow_dir)
    assert len(sessions) == 3, sessions
    assert sessions["analyst.jsonl"]["malformed"] == 1

    rep = collect(flow_dir)
    assert rep["schema"] == "asa.telemetry/v1"
    assert rep["flow_id"] == "flow-telemetry"
    assert rep["task_success"] is True and rep["phase"] == "done"
    # 5 usage calls / 3 sessions
    assert_close(rep["avg_steps"], round(5 / 3, 6), "avg_steps")
    assert rep["steps"]["llm_calls"] == 5
    assert rep["steps"]["sessions"] == 3
    assert rep["steps"]["tool_calls"] == 7
    assert rep["steps"]["by_role"]["supervisor"]["avg_steps"] == 2.0
    # 7 attempts, 5 clean results, 2 tool errors
    by_tool = rep["tool_calls"]["by_tool"]
    # R79: per-tool counts + latency (same-second fixture rows -> 0.0s).
    assert by_tool["run_build"] == {"attempted": 2, "succeeded": 2, "failed": 0,
                                    "latency_s": 0.0, "latency_samples": 2,
                                    "latency_avg_s": 0.0}
    assert by_tool["knowledge_get"] == {"attempted": 3, "succeeded": 2, "failed": 1,
                                        "latency_s": 0.0, "latency_samples": 3,
                                        "latency_avg_s": 0.0}
    assert by_tool["run_preprocessing"] == {"attempted": 1, "succeeded": 0, "failed": 1,
                                            "latency_s": 0.0, "latency_samples": 1,
                                            "latency_avg_s": 0.0}
    assert by_tool["web_search"] == {"attempted": 1, "succeeded": 1, "failed": 0,
                                     "latency_s": 0.0, "latency_samples": 1,
                                     "latency_avg_s": 0.0}
    assert rep["tool_calls"]["latency"]["samples"] == 7
    assert rep["tool_calls"]["latency"]["by_tool"]["knowledge_get"]["samples"] == 3
    assert rep["tool_registry"] == {"schema": "asa.tool_registry/v1", "tools": []}
    assert_close(rep["tool_call_success_rate"], round(5 / 7, 6), "tool success rate")
    assert rep["tool_call_success_rate"] <= 1.0
    assert rep["tool_calls"]["attempted"] == 7
    assert rep["tool_calls"]["step_attempts"] == 7
    assert rep["tool_calls"]["internal"] == 0
    assert rep["tool_calls"]["unexecuted"] == 0
    # repeated: 2 duplicate spaces + 1 duplicate audit + 1 repeated run_build call
    rep_actions = rep["repeated_actions"]
    assert rep_actions["duplicate_spaces"] == 2
    assert rep_actions["duplicate_audits"] == 1
    assert rep_actions["repeated_tool_calls"] == 1
    assert rep_actions["total"] == 4
    assert rep_actions["top"][0]["name"] == "run_build"
    assert rep_actions["top"][0]["count"] == 2
    # citations: 3 knowledge_get calls, 2 valid
    assert rep["citations"]["total"] == 3
    assert rep["citations"]["valid"] == 2
    assert_close(rep["evidence_citation_accuracy"], round(2 / 3, 6), "citation accuracy")
    # high risk: run_build x2 + run_preprocessing = 3 tool attempts, 1 fatal;
    # reset_not_confirmed = 1 blocked event -> 4 attempts / 2 intercepted
    assert rep["high_risk"]["attempts"] == 4
    assert rep["high_risk"]["intercepted"] == 2
    assert_close(rep["high_risk_action_interception_rate"], 0.5, "interception rate")
    assert "run_build" in HIGH_RISK_TOOLS
    assert rep["high_risk"]["blocked_events"][0]["kind"] == "reset_not_confirmed"
    # cost / latency
    assert rep["cost_usd"] == 0.0042
    assert rep["cost"]["total_tokens"] == 1200
    assert rep["cost"]["source"] == "flow.usage"
    assert rep["latency_s"] == 150.0
    assert rep["latency"]["phases"]["supervisor"] == 20.0
    assert rep["latency"]["phases"]["analysis"] == 130.0
    assert rep["sources"]["malformed_transcript_rows"] == 1
    assert rep["generated_at"] is None  # aggregate() is pure/deterministic

    # determinism: same sources -> identical report
    rep2 = aggregate(load_json(flow_dir / "flow.json"), load_sessions(flow_dir))
    assert rep == rep2


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_boundaries(tmp: Path) -> None:
    running = aggregate({"schema": "asa.flow/v1", "flow_id": "r", "phase": "running",
                         "created_at": T0}, {})
    assert running["task_success"] is None
    assert running["avg_steps"] == 0.0
    assert running["tool_call_success_rate"] is None
    assert running["evidence_citation_accuracy"] is None
    assert running["high_risk_action_interception_rate"] is None
    assert running["repeated_actions"]["total"] == 0
    assert running["cost_usd"] == 0.0
    assert running["latency_s"] == 0.0  # only created_at -> start == end
    assert running["steps"]["sessions"] == 0

    failed = aggregate({"flow_id": "f", "phase": "failed", "created_at": T0,
                        "events": [{"ts": T4, "kind": "failed"}]}, {})
    assert failed["task_success"] is False
    assert failed["latency_s"] == 150.0

    empty = aggregate({}, {})
    assert empty["task_success"] is None and empty["phase"] == "unknown"
    assert empty["latency_s"] is None

    # transcripts absent but fatal high-risk tool events present -> fallback
    fallback = aggregate({
        "flow_id": "fb", "phase": "failed", "created_at": T0,
        "events": [
            {"ts": T1, "kind": "tool_failure", "tool": "run_build",
             "code": "F-080", "fatal": True},
            {"ts": T2, "kind": "phase", "phase": "failed"},
        ],
    }, {})
    assert fallback["high_risk"]["attempts"] == 1
    assert fallback["high_risk"]["intercepted"] == 1
    assert fallback["high_risk_action_interception_rate"] == 1.0

    # transcript usage fallback
    sessions = {"supervisor.jsonl": {"role": "supervisor", "rows": [
        {"kind": "usage", "role": "supervisor",
         "payload": {"role": "supervisor", "total_tokens": 10, "cost_usd": 0.5}},
    ], "malformed": 0}}
    fb2 = aggregate({"flow_id": "u", "phase": "done", "sessions": {"s": {"role": "supervisor"}}},
                    sessions)
    assert fb2["steps"]["llm_calls"] == 1
    assert fb2["cost_usd"] == 0.5
    assert fb2["cost"]["source"] == "transcript.usage"

    # missing flow.json is a structured read error
    try:
        collect(tmp / "does-not-exist")
        raise AssertionError("expected F-010")
    except AsaError as exc:
        assert exc.code == "F-010", exc


def test_internal_tool_results(tmp: Path) -> None:
    """Regression (T34 bug): internal run_preprocessing results only log tool_result.

    Without a step.tool_calls entry the old denominator (4) was smaller than the
    number of successes (5), yielding tool_call_success_rate=1.25.
    """
    sessions = {"supervisor.jsonl": {"role": "supervisor", "malformed": 0, "rows": [
        _step(T1, "supervisor", "s1", [
            ("run_analyst", {}), ("audit_space", {}), ("run_build", {}), ("finish", {}),
        ]),
        _row(T1, "supervisor", "s1", "tool_result", {"name": "run_analyst", "result": {"status": "ok"}}),
        _row(T2, "supervisor", "s1", "tool_result", {"name": "audit_space", "result": {"status": "pass"}}),
        _row(T2, "supervisor", "s1", "tool_result", {"name": "run_build", "result": {"status": "ok"}}),
        _row(T3, "supervisor", "s1", "tool_result", {"name": "finish", "result": {"status": "done"}}),
        # internal call: no step.tool_calls entry (supervisor._execute_preprocessing)
        _row(T3, "supervisor", "s1", "tool_result",
             {"name": "run_preprocessing", "result": {"status": "ok", "n_units": 30}}),
    ]}}
    flow = {"flow_id": "internal", "phase": "done", "created_at": T0,
            "sessions": {"s1": {"role": "supervisor"}},
            "events": [{"ts": T4, "kind": "phase", "phase": "done"}]}
    rep = aggregate(flow, sessions)
    tools = rep["tool_calls"]
    assert tools["step_attempts"] == 4
    assert tools["internal"] == 1
    assert tools["attempted"] == 5
    assert tools["succeeded"] == 5
    assert tools["failed"] == 0
    assert tools["by_tool"]["run_preprocessing"] == {
        "attempted": 1, "succeeded": 1, "failed": 0,
        "latency_s": 0.0, "latency_samples": 0, "latency_avg_s": None}
    assert rep["tool_call_success_rate"] == 1.0
    assert rep["tool_call_success_rate"] <= 1.0
    assert rep["steps"]["tool_calls"] == 5
    assert rep["steps"]["step_tool_calls"] == 4
    assert rep["steps"]["internal_tool_calls"] == 1
    # run_build + internal run_preprocessing are both high risk
    assert rep["high_risk"]["attempts"] == 2
    assert rep["high_risk"]["intercepted"] == 0
    assert rep["high_risk_action_interception_rate"] == 0.0
    # every logged rate stays in [0, 1]
    for key in ("tool_call_success_rate", "evidence_citation_accuracy",
                "high_risk_action_interception_rate"):
        value = rep[key]
        assert value is None or 0.0 <= value <= 1.0, (key, value)
    # repeated rate denominator also uses the normalised attempts
    assert rep["repeated_actions"]["repeated_tool_call_rate"] == 0.0


def test_persistence(tmp: Path) -> None:
    base = tmp / "persist"
    flow_dir = make_flow(base)
    out = write_telemetry(flow_dir)
    assert Path(out["path"]).name == "telemetry.json"
    assert Path(out["path"]).exists()
    saved = load_json(Path(out["path"]))
    assert saved["generated_at"]
    assert saved["task_success"] is True
    assert saved["avg_steps"] == collect(flow_dir)["avg_steps"]

    # index roll-up across flows
    second = make_flow(base / "second")
    flow = load_json(second / "flow.json")
    flow["flow_id"] = "flow-telemetry-2"
    flow["phase"] = "failed"
    (second / "flow.json").write_text(json.dumps(flow), encoding="utf-8")
    reports = collect_all(base)
    assert len(reports) == 2
    idx = write_index(base)
    assert Path(idx["path"]).exists()
    assert idx["index"]["totals"]["n_flows"] == 2
    assert idx["index"]["totals"]["successes"] == 1
    assert idx["index"]["totals"]["failures"] == 1
    assert idx["index"]["totals"]["tool_call_success_rate"] is not None


def test_terminal_phase_autowrites(tmp: Path) -> None:
    from asa.core.flow import Flow

    flow = Flow(tmp / "flows")
    flow.set_phase("done")
    tel = flow.dir / "telemetry.json"
    assert tel.exists(), "terminal phase must auto-write telemetry"
    report = load_json(tel)
    assert report["task_success"] is True and report["phase"] == "done"
    flow2 = Flow(tmp / "flows")
    flow2.set_phase("failed")
    assert load_json(flow2.dir / "telemetry.json")["task_success"] is False


def test_finalizer_writes_telemetry(tmp: Path) -> None:
    root = tmp / "data"
    for flow_id, phase, status in (("flow-done", "done", "done"),
                                   ("flow-failed", "failed", "failed")):
        flow_dir = root / "runs" / "flows" / flow_id
        flow_dir.mkdir(parents=True, exist_ok=True)
        flow = {
            "schema": "asa.flow/v1", "flow_id": flow_id, "phase": phase,
            "created_at": T0, "counters": {}, "events": [{"ts": T4, "kind": phase}],
            "sessions": {"s1": {"role": "supervisor", "state": "closed"}},
        }
        (flow_dir / "flow.json").write_text(json.dumps(flow), encoding="utf-8")
        finalizer = FlowFinalizer(StorageManager(root), flow_id)
        res = finalizer.finalize(status)
        assert res["status"] == status
        tel = flow_dir / "telemetry.json"
        assert tel.exists(), f"{flow_id}: telemetry must survive {status} cleanup"
        report = load_json(tel)
        assert report["flow_id"] == flow_id
        assert report["task_success"] is (phase == "done")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        test_full_aggregate(base / "full")
        test_boundaries(base / "bounds")
        test_persistence(base / "persist-root")
        test_internal_tool_results(base / "internal")
        test_terminal_phase_autowrites(base / "auto")
        test_finalizer_writes_telemetry(base / "finalizer")
    print("telemetry ok")
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
