"""Runtime/lifecycle acceptance tests for the independent-session agent design.

Covers (task t1 acceptance):
* five roles each with their own transcript, all bound to one flow_id;
* flow-level cancel stops every session/loop;
* no cross-flow session reuse;
* Coordinator cannot invoke the Supervisor;
* rejection -> re-check -> three failures, with effort escalation;
* effort/reasoning-token accounting and temperature=0.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.agents.orchestrator import RunConfig, run_pipeline  # noqa: E402
from asa.agents.runtime import AgentRuntime  # noqa: E402
from asa.agents.tools import AgentTools, ROLE_TOOLS, tool_names  # noqa: E402
from asa.core.errors import AsaError  # noqa: E402
from asa.core.readers import Dataset, read_dataset  # noqa: E402
from asa.llm.provider import FakeProvider  # noqa: E402


def make_npz(path: Path, n_subjects: int = 10) -> None:
    rng = np.random.default_rng(0)
    X, y, sub = [], [], []
    for s in range(n_subjects):
        for k in range(3):
            label = (s + k) % 2
            t = np.arange(500) / 200.0
            amp = 3.0 if label else 0.4
            X.append(amp * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 1, (3, 500)))
            y.append(label)
            sub.append(f"S{s:03d}")
    np.savez(path, X=np.stack(X), labels=np.array(y), subjects=np.array(sub), sfreq=200.0)


def datasets(root: Path):
    make_npz(root / "all.npz")
    ds = read_dataset(root / "all.npz")
    train = Dataset([u for u in ds.units if u.subject < "S007"], ds.source_format, ds.sfreq)
    val = Dataset([u for u in ds.units if u.subject >= "S007"], ds.source_format, ds.sfreq)
    return train, val


def proposal(task_id: str = "t1") -> dict:
    return {
        "task_card": {"task_id": task_id, "dataset": "synthetic", "task_family": "test",
                      "classes": ["0", "1"], "unit": "recording", "data_facts": {},
                      "hypotheses": [
                          {"id": "H1", "kind": "preprocessing",
                           "statement": "bandpass/notch remove drift and line noise",
                           "falsification": "post-filter spectra show no attenuation"},
                          {"id": "H2", "kind": "feature",
                           "statement": "bandpower separates classes",
                           "direction": "class 1 has higher alpha-band power",
                           "falsification": "inner-CV BA is not above majority baseline"},
                      ]},
        "preprocessing": {"bandpass": [0.1, 40.0], "notch": 50.0, "resample_hz": None,
                          "window_s": None, "step_s": None,
                          "unit_mapping": {"unit": "trial", "array": "single"}},
    }


def space(plan_id: str = "p1") -> dict:
    return {"schema": "asa.candidate_space/v1",
            "selection_rule": {"fitted_on": "train only", "procedure": "subject-grouped inner CV",
                               "primary_metric": "balanced_accuracy",
                               "tie_break": "worst-fold BA, fewer features"},
            "plans": [
                {"id": plan_id, "features": "bandpower_meanstd", "feature_params": {},
                 "classifier": "hgb", "classifier_params": {}, "hypothesis_id": "H2",
                 "rationale": "test", "expected_direction": "higher alpha for class 1",
                 "falsification": "BA stays at baseline"}]}


PASS = {"verdict": "pass", "findings": []}


def tool_call(name: str, **args) -> dict:
    return {"content": None, "tool_calls": [{"id": None, "name": name, "arguments": args}]}


FINAL = json.dumps({"status": "done"})


def coordinator_script(builds: int = 1) -> list:
    script = [tool_call("run_analyst", instruction="design"), tool_call("audit_space")]
    script.append(tool_call("run_build"))
    for _ in range(builds - 1):
        script.append(tool_call("run_analyst", instruction="optimize"))
        script.append(tool_call("audit_space"))
        script.append(tool_call("run_build"))
    script.append(tool_call("finish"))
    script.append(FINAL)
    return script


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_transcripts_and_usage():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train, val = datasets(root)
        provider = FakeProvider({
            "supervisor": [json.dumps(proposal())],
            "analyst": [json.dumps(space())],
            "evidence": [json.dumps(PASS)],
            "method": [json.dumps(PASS)],
            "coordinator": coordinator_script(1),
        })
        cfg = RunConfig(name="runtime-test", workdir=root / "runs",
                        asset_out=root / "assets" / "runtime-test", auto_rounds=0)
        res = run_pipeline(train, val, cfg, provider)
        flow_id = res["flow"]
        flow_dir = root / "runs" / "flows" / flow_id
        flow = read_json(flow_dir / "flow.json")

        # 1) same flow_id, five independent role transcripts.
        assert flow["flow_id"] == flow_id
        for role in ("supervisor", "coordinator", "analyst", "evidence", "method"):
            path = flow_dir / "sessions" / f"{role}.jsonl"
            assert path.exists(), f"missing transcript {role}"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            assert rows and all(r["flow_id"] == flow_id for r in rows), role
            assert all(r["role"] == role for r in rows), role
        assert len({str(p) for p in (flow_dir / "sessions").glob("*.jsonl")}) == 5

        # 2) flow.json records every session with the same flow_id.
        sessions = list(flow["sessions"].values())
        assert len(sessions) >= 5
        assert {s["role"] for s in sessions} >= {"supervisor", "coordinator", "analyst",
                                                 "evidence", "method"}
        assert all(s["flow_id"] == flow_id for s in sessions)
        assert all(s["state"] == "closed" for s in sessions), flow["sessions"]

        # 3) handoff JSON replaces shared history.
        handoff = read_json(flow_dir / "handoff" / "supervisor_to_coordinator.json")
        assert handoff["flow_id"] == flow_id and handoff["from"] == "supervisor"
        assert handoff["approval"]["schema"] == "asa.approval/v1"

        # 4) effort + reasoning tokens recorded; temperature is 0.
        usage = flow["usage"]
        assert usage["totals"]["reasoning_tokens"] > 0, usage
        by_role = usage["by_role"]
        assert by_role["supervisor"]["efforts"] == ["standard"]
        assert by_role["coordinator"]["efforts"] == ["low"]
        assert by_role["analyst"]["efforts"] == ["standard"]
        assert by_role["evidence"]["efforts"] == ["high"]
        assert by_role["method"]["efforts"] == ["high"]
        assert set(provider.temperatures) == {0.0}
        print("transcripts/usage ok:", flow_id, usage["totals"])


def test_rejection_recheck_three_failures():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train, val = datasets(root)

        def reject(proposal_obj, meta):
            return {"approved": False, "question": "Please re-check the window length."}

        provider = FakeProvider({
            "supervisor": [json.dumps(proposal(f"t{i}")) for i in range(3)],
        })
        cfg = RunConfig(name="reject-test", workdir=root / "runs",
                        asset_out=root / "assets" / "reject-test", approve_mode="user")
        try:
            run_pipeline(train, val, cfg, provider, approver=reject)
            raise AssertionError("expected F-091")
        except AsaError as exc:
            assert exc.code == "F-091", exc

        flow_dirs = list((root / "runs" / "flows").iterdir())
        assert len(flow_dirs) == 1
        flow = read_json(flow_dirs[0] / "flow.json")
        assert flow["phase"] == "failed", flow["phase"]
        assert flow["counters"]["user_rejections"] == 3, flow["counters"]
        sup_sessions = [s for s in flow["sessions"].values() if s["role"] == "supervisor"]
        assert len(sup_sessions) == 3
        assert [s["effort"] for s in sup_sessions] == ["standard", "high", "high"]
        assert [e for r, e in provider.efforts if r == "supervisor"] == ["standard", "high", "high"]
        rows = [json.loads(line) for line in
                (flow_dirs[0] / "sessions" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len([r for r in rows if r["kind"] == "input"]) == 3
        # the user question is handed back to the new Supervisor session
        assert any("window length" in json.dumps(r["payload"], ensure_ascii=False) for r in rows)
        print("rejection/recheck ok: 3 proposals, efforts standard/high/high")


def test_reject_then_approve_handoff():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train, val = datasets(root)
        decisions = iter([
            {"approved": False, "question": "Use a shorter window."},
            {"approved": True},
        ])

        def approver(proposal_obj, meta):
            return next(decisions)

        provider = FakeProvider({
            "supervisor": [json.dumps(proposal("v1")), json.dumps(proposal("v2"))],
            "analyst": [json.dumps(space())],
            "evidence": [json.dumps(PASS)],
            "method": [json.dumps(PASS)],
            "coordinator": coordinator_script(1),
        })
        cfg = RunConfig(name="approve-test", workdir=root / "runs",
                        asset_out=root / "assets" / "approve-test", approve_mode="user")
        res = run_pipeline(train, val, cfg, provider, approver=approver)
        assert Path(res["asset"]).joinpath("asset.json").exists()
        flow_dir = root / "runs" / "flows" / res["flow"]
        flow = read_json(flow_dir / "flow.json")
        assert flow["phase"] == "done"
        assert flow["counters"]["user_rejections"] == 1
        sup = [s for s in flow["sessions"].values() if s["role"] == "supervisor"]
        assert [s["effort"] for s in sup] == ["standard", "high"]
        handoff = read_json(flow_dir / "handoff" / "supervisor_to_coordinator.json")
        assert handoff["proposal_attempt"] == 2
        # hash gate: tampering the approved bundle invalidates the approval
        from asa.core.proposal import verify_approval
        bundle = {"schema": "asa.proposal/v1",
                  "task_card": handoff["task_card"]["body"],
                  "preprocessing": handoff["preprocessing"]["spec"]}
        verify_approval(handoff["approval"], bundle)
        bundle["task_card"]["task_id"] = "tampered"
        try:
            verify_approval(handoff["approval"], bundle)
            raise AssertionError("expected F-003")
        except AsaError as exc:
            assert exc.code == "F-003"
        print("reject->approve ok: handoff approval hash verified")


def test_flow_cancel_stops_all_sessions():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        provider = FakeProvider({})
        rt = AgentRuntime(root / "runs", provider)
        fr = rt.start_flow()
        sessions = [fr.open_session(role) for role in
                    ("supervisor", "coordinator", "analyst", "evidence", "method")]
        assert all(fr.loops[s.session_id].alive for s in sessions)
        assert len(read_json(fr.flow.flow_path)["sessions"]) == 5

        rt.cancel_flow(fr.flow_id, reason="user reset")
        flow = read_json(fr.flow.flow_path)
        assert flow["phase"] == "aborted"
        for sid, rec in flow["sessions"].items():
            assert rec["state"] == "cancelled", (sid, rec)
        assert not any(loop.alive for loop in fr.loops.values())
        # a cancelled flow refuses new work / new sessions
        try:
            fr.open_session("analyst")
            raise AssertionError("expected F-321")
        except AsaError as exc:
            assert exc.code == "F-321"
        print("flow cancel ok: all 5 sessions cancelled")


def test_no_cross_flow_reuse():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rt = AgentRuntime(root / "runs", FakeProvider({}))
        fr1 = rt.start_flow()
        fr2 = rt.start_flow()
        session = fr1.open_session("analyst")
        assert session.flow_id == fr1.flow_id
        assert fr1.flow_id != fr2.flow_id
        try:
            fr2.submit(session, {"x": 1})
            raise AssertionError("expected F-322")
        except AsaError as exc:
            assert exc.code == "F-322"
        rt.reset_flow(fr1.flow_id)
        assert fr1.state == "reset"
        assert rt.get(fr1.flow_id) is None
        rt.cancel_flow(fr2.flow_id)
        print("cross-flow isolation ok")


def test_coordinator_cannot_call_supervisor():
    tools = AgentTools()
    names = set(tool_names("coordinator"))
    assert names == {"run_analyst", "audit_space", "run_build", "finish"}, names
    assert not any("supervisor" in n for n in names)
    assert "supervisor" not in {t["function"]["name"] for t in ROLE_TOOLS["coordinator"]}
    for forbidden in ("run_supervisor", "start_supervisor", "supervisor"):
        result = tools.execute("coordinator", forbidden, {})
        assert "error" in result, result
    # and the supervisor tool surface is not exposed to the coordinator
    assert "run_preprocessing" not in names
    print("coordinator isolation ok")


def test_needs_revision_escalates_analyst():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train, val = datasets(root)
        needs = {"verdict": "needs_revision", "findings": [
            {"id": "f1", "severity": "medium", "problem": "weak baseline",
             "requiredFix": "add a simpler plan"}]}
        coordinator = [
            tool_call("run_analyst", instruction="design"),
            tool_call("audit_space"),
            tool_call("run_analyst", instruction="revise"),
            tool_call("audit_space"),
            tool_call("run_build"),
            tool_call("finish"),
            FINAL,
        ]
        provider = FakeProvider({
            "supervisor": [json.dumps(proposal())],
            "analyst": [json.dumps(space("p1")), json.dumps(space("p2"))],
            "evidence": [json.dumps(needs), json.dumps(PASS)],
            "method": [json.dumps(PASS), json.dumps(PASS)],
            "coordinator": coordinator,
        })
        cfg = RunConfig(name="revise-test", workdir=root / "runs",
                        asset_out=root / "assets" / "revise-test")
        res = run_pipeline(train, val, cfg, provider)
        flow = read_json(root / "runs" / "flows" / res["flow"] / "flow.json")
        # analyst escalated standard -> high after needs_revision; audits fixed high.
        assert flow["usage"]["by_role"]["analyst"]["efforts"] == ["standard", "high"], \
            flow["usage"]["by_role"]
        assert flow["usage"]["by_role"]["evidence"]["efforts"] == ["high"]
        assert flow["usage"]["by_role"]["method"]["efforts"] == ["high"]
        print("needs_revision escalation ok")


def test_split_choice_is_user_selected_and_frozen():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train, val = datasets(root)
        provider = FakeProvider({
            "supervisor": [json.dumps(proposal())],
            "analyst": [json.dumps(space())],
            "evidence": [json.dumps(PASS)],
            "method": [json.dumps(PASS)],
            "coordinator": coordinator_script(1),
        })
        cfg = RunConfig(name="kfold-test", workdir=root / "runs",
                        asset_out=root / "assets" / "kfold-test",
                        split_choice={"mode": "kfold", "k": 3, "seed": 0})
        res = run_pipeline(train, val, cfg, provider)
        flow_dir = root / "runs" / "flows" / res["flow"]
        flow = read_json(flow_dir / "flow.json")
        assert flow["phase"] == "done"
        assert any(e["kind"] == "split_frozen" for e in flow["events"])
        plan_path = flow_dir / "split" / "split_plan.json"
        assert plan_path.exists()
        plan = read_json(plan_path)
        assert plan["mode"] == "kfold" and plan["n_folds"] == 3
        asset = read_json(Path(res["asset"]) / "asset.json")
        assert asset["validation"]["protocol"] == "oof"
        assert asset["validation"]["evaluation_kind"] == "cross_validation"
        # the analyst handoff carries split counts, never test labels/raw paths
        handoff = read_json(flow_dir / "handoff" / "handoff.json")
        assert "split" in handoff and "folds" in handoff["split"]
        assert "record_ids" not in json.dumps(handoff)
        print("split choice/freeze ok: kfold 3")


def test_flow_token_budget():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train, val = datasets(root)
        provider = FakeProvider({"supervisor": [json.dumps(proposal())]})
        cfg = RunConfig(name="budget-test", workdir=root / "runs",
                        asset_out=root / "assets" / "budget-test",
                        max_flow_tokens=10)
        try:
            run_pipeline(train, val, cfg, provider)
            raise AssertionError("expected F-320")
        except AsaError as exc:
            assert exc.code == "F-320", exc
        flow_dir = next((root / "runs" / "flows").iterdir())
        flow = read_json(flow_dir / "flow.json")
        assert flow["phase"] == "failed"
        assert flow["usage"]["totals"]["total_tokens"] > 10
        print("token budget ok: F-320")


def test_toolpack_new_tool_flow():
    from asa.agents.toolpack import ToolPack
    with tempfile.TemporaryDirectory() as tmp:
        tp = ToolPack(Path(tmp) / "tools")
        assert not tp.has("custom_ws")
        first = tp.request("custom_ws", reason="window size not covered", spec={"window_s": 2})
        assert first["status"] == "registered"
        assert tp.has("custom_ws")
        assert tp.request("custom_ws")["status"] == "exists"
        tools = AgentTools(toolpack=tp)
        result = tools.execute("supervisor", "request_new_tool",
                               {"name": "another", "reason": "test"})
        assert result["status"] == "registered", result
        assert "request_new_tool" not in tool_names("coordinator")
        # R52: run_preprocessing is permission-gated and dispatched to the
        # orchestrator-provided executor (the ToolPack only authors new tools).
        seen = []
        exec_tools = AgentTools(preprocessor=lambda a: seen.append(a) or {
            "status": "ok", "n_units": 3})
        ran = exec_tools.execute("supervisor", "run_preprocessing", {"spec": {"window_s": 2}})
        assert ran == {"status": "ok", "n_units": 3, "attempts": 1}, ran
        assert seen and seen[0]["spec"] == {"window_s": 2}
        missing = AgentTools().execute("supervisor", "run_preprocessing", {"spec": {}})
        assert missing["error"] == "unavailable" and missing["fatal"], missing
        print("tool pack ok")


def test_retrieval_bridge_is_optional():
    class DummyRetrieval:
        def __init__(self):
            self.calls = []

        def handles(self, name):
            return name == "knowledge_search"

        def execute_tool(self, role, name, args):
            self.calls.append((role, name, args))
            return {"results": [], "budget": {"remaining": {"local": 7}}}

    retrieval = DummyRetrieval()
    tools = AgentTools(retrieval=retrieval)
    out = tools.execute("analyst", "knowledge_search", {"query": "eeg"})
    assert out["budget"]["remaining"]["local"] == 7, out
    assert retrieval.calls == [("analyst", "knowledge_search", {"query": "eeg"})]
    # unrelated tools keep the old path
    plain = AgentTools()
    assert "error" in plain.execute("analyst", "knowledge_search", {"query": "eeg"})
    print("retrieval bridge ok")


def main():
    test_transcripts_and_usage()
    test_rejection_recheck_three_failures()
    test_reject_then_approve_handoff()
    test_needs_revision_escalates_analyst()
    test_split_choice_is_user_selected_and_frozen()
    test_flow_token_budget()
    test_flow_cancel_stops_all_sessions()
    test_no_cross_flow_reuse()
    test_coordinator_cannot_call_supervisor()
    test_toolpack_new_tool_flow()
    test_retrieval_bridge_is_optional()
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
