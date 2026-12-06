"""Failure policy / context / duplicate tests (R97-R99)."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import time
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from asa.agents.context import ContextBudget, estimate_tokens  # noqa: E402
from asa.agents.dedup import (findings_summary, is_duplicate, plan_sigs,  # noqa: E402
                              space_hash)
from asa.agents.orchestrator import RunConfig, run_pipeline  # noqa: E402
from asa.agents.sandbox import run_python, SandboxTool  # noqa: E402
from asa.agents.session import AgentSession  # noqa: E402
from asa.agents.tools import AgentTools  # noqa: E402
from asa.core.errors import AsaError  # noqa: E402
from asa.llm.provider import ChatProvider  # noqa: E402
from test_agent_runtime import (PASS, coordinator_script, datasets, proposal,  # noqa: E402
                                read_json, space, tool_call)


def _http_error(code: int, body: str = "") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://provider.test", code, "error", {},
                                  io.BytesIO(body.encode()))


def _ok(content: str = '{"ok": true}') -> dict:
    return {"choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}


def test_provider_retry_then_success():
    calls = []

    def transport(body):
        calls.append(body)
        if len(calls) <= 3:
            raise _http_error(503)
        return _ok()

    delays = []
    provider = ChatProvider("k", transport=transport, retry_delay=10, sleeper=delays.append)
    out = provider.complete("system", "user")
    assert out == '{"ok": true}'
    assert len(calls) == 4
    assert delays == [10, 10, 10], delays
    assert len(provider.retry_events) == 3
    print("provider retry ok: 1+3 attempts, delay 10s")


def test_output_budget_default_and_override():
    from asa.agents.session import _output_budget, DEFAULT_MAX_OUTPUT_TOKENS

    assert DEFAULT_MAX_OUTPUT_TOKENS == 80_000
    assert _output_budget("high") == 80_000
    assert _output_budget("standard") == 80_000
    assert _output_budget("high", 120_000) == 120_000
    assert _output_budget("off", 16_000) == 16_000
    print("agent output budget default/override ok")


def test_provider_retries_incomplete_read():
    import http.client

    calls = []

    def transport(body):
        calls.append(body)
        if len(calls) == 1:
            raise http.client.IncompleteRead(b"")
        return _ok()

    provider = ChatProvider("k", transport=transport, retry_delay=0)
    assert provider.complete("s", "u") == '{"ok": true}'
    assert len(calls) == 2, len(calls)
    print("provider retries IncompleteRead ok")


def test_provider_exhaustion_f320_and_4xx_no_retry():
    calls = []

    def always_429(body):
        calls.append(1)
        raise _http_error(429)

    p = ChatProvider("k", transport=always_429, retry_delay=0)
    try:
        p.complete("s", "u")
        raise AssertionError("expected F-320")
    except AsaError as exc:
        assert exc.code == "F-320" and len(calls) == 4, (exc.code, len(calls))
        assert exc.detail.get("reason") == "PROVIDER_EXHAUSTED"

    calls2 = []

    def bad_request(body):
        calls2.append(1)
        raise _http_error(400, '{"error":{"message":"bad request"}}')

    p2 = ChatProvider("k", transport=bad_request, retry_delay=0)
    try:
        p2.complete("s", "u")
        raise AssertionError("expected F-320")
    except AsaError as exc:
        assert exc.code == "F-320" and len(calls2) == 1, (exc, len(calls2))
    print("provider exhaustion/4xx ok")


def test_provider_context_error_compresses_retry():
    calls = []

    def transport(body):
        calls.append(body)
        if len(calls) == 1:
            raise _http_error(400, '{"error":{"code":"context_length_exceeded"}}')
        return _ok('{"ok": true}')

    provider = ChatProvider("k", transport=transport, context_window=2000)
    with tempfile.TemporaryDirectory() as tmp:
        session = AgentSession("analyst", provider, "ROLE: analyst", Path(tmp) / "t.jsonl")
        payload = {"findings": [{"id": f"f{i}", "severity": "high",
                                 "problem": "x" * 200, "requiredFix": "y" * 200}
                                for i in range(30)],
                   "task_card": {"task_id": "t", "classes": ["a", "b"],
                                 "narrative": "z" * 5000}}
        out = session.ask(payload)
        assert out == {"ok": True}
        assert len(calls) == 2, len(calls)
        text = (Path(tmp) / "t.jsonl").read_text()
        assert "context_retry" in text and "context_report" in text
    print("provider context compression retry ok")


def test_provider_effort_vocabulary_and_422_fallback():
    bodies = []

    def transport(body):
        bodies.append(dict(body))
        return _ok('{"ok": true}')

    p = ChatProvider("k", transport=transport)
    assert json.loads(p.complete("ROLE: x", "hi", json_mode=False,
                                 effort="standard"))["ok"] is True
    assert bodies[-1]["reasoning_effort"] == "medium", bodies[-1]
    assert json.loads(p.complete("ROLE: x", "hi", json_mode=False,
                                 effort="high"))["ok"] is True
    assert bodies[-1]["reasoning_effort"] == "high"

    calls = []

    def reject_effort(body):
        calls.append(body.get("reasoning_effort"))
        if body.get("reasoning_effort") is not None:
            raise _http_error(422, '{"error":{"message":"reasoning_effort: unknown variant"}}')
        return _ok('{"ok": true}')

    p2 = ChatProvider("k", transport=reject_effort, retries=0)
    assert json.loads(p2.complete("ROLE: x", "hi", json_mode=False,
                                  effort="high"))["ok"] is True
    assert calls == ["high", None], calls
    assert p2.last_usage.get("downgraded") is True
    print("provider effort vocabulary/422 fallback ok")


def test_web_tools_reject_invalid_arguments_without_fatal():
    class WebSpy:
        def __init__(self):
            self.searches = 0
            self.fetches = 0

        def search(self, query, count=5):
            self.searches += 1
            return []

        def fetch(self, url):
            self.fetches += 1
            return {"title": "x", "content": ""}

    web = WebSpy()
    tools = AgentTools(web=web)
    empty = tools.execute("analyst", "web_search", {})
    assert empty["error"] == "invalid_arguments" and not empty["fatal"], empty
    assert web.searches == 0
    bad_url = tools.execute("analyst", "web_fetch", {"url": "file:///etc/passwd"})
    assert bad_url["error"] == "invalid_arguments" and not bad_url["fatal"], bad_url
    assert web.fetches == 0
    good = tools.execute("analyst", "web_search", {"query": "EEG"})
    assert good.get("results") == [] and web.searches == 1
    print("web tools: invalid args non-fatal, no backend call")


def test_web_fetch_404_is_non_fatal():
    class Web404:
        def search(self, query, count=5):
            return []

        def fetch(self, url):
            raise AsaError("F-041", "web request failed: HTTP Error 404: Not Found",
                           {"reason": "HTTP_CLIENT_ERROR", "http_status": 404,
                            "retryable": False})

    res = AgentTools(web=Web404()).execute(
        "knowledge_auditor", "web_fetch", {"url": "https://browse-export.arxiv.org/x"})
    assert res["error"] == "F-041", res
    assert res["fatal"] is False and res["retryable"] is False, res
    print("web_fetch 4xx: non-retryable, non-fatal (audit continues)")


def test_tool_retry_and_fatal():
    calls = []

    def flaky(args):
        calls.append(1)
        if len(calls) < 3:
            return {"error": "transient", "retryable": True, "fatal": False}
        return {"ok": True}

    tools = AgentTools(custom_tools={"flaky": flaky})
    result = tools.execute("analyst", "flaky", {})
    assert result.get("ok") is True and len(calls) == 3, (result, calls)

    attempts = []

    def denied(args):
        attempts.append(1)
        return {"error": "forbidden", "fatal": True, "retryable": False}

    tools2 = AgentTools(custom_tools={"denied": denied})
    result = tools2.execute("analyst", "denied", {})
    assert result.get("fatal") is True and len(attempts) == 1

    class BudgetRetrieval:
        def handles(self, name):
            return name == "knowledge_search"

        def execute_tool(self, role, name, args):
            raise AsaError("F-040", "search budget exhausted", {"limit": 8, "used": 8})

    tools3 = AgentTools(retrieval=BudgetRetrieval())
    result = tools3.execute("analyst", "knowledge_search", {"query": "x"})
    assert result.get("fatal") is True and result.get("error") == "F-040"
    print("tool retry/fatal ok")


def test_knowledge_auditor_budget_is_nonfatal():
    class BudgetRetrieval:
        def handles(self, name):
            return name in ("web_search", "web_fetch")

        def execute_tool(self, role, name, args):
            raise AsaError("F-040", "search budget exhausted: web 3/3",
                           {"limit": 3, "used": 3})

    tools = AgentTools(retrieval=BudgetRetrieval())
    first = tools.execute("knowledge_auditor", "web_search", {"query": "x"})
    assert first.get("fatal") is False and first.get("budget_exhausted") is True, first
    second = tools.execute("knowledge_auditor", "web_fetch", {"url": "https://e.test"})
    assert second.get("fatal") is False and "web budget exhausted" in second.get("message")
    print("knowledge auditor budget exhaustion is non-fatal")


def test_builtin_tool_timeout_and_sandbox():
    class SlowKnowledge:
        def search(self, query, top_k=8):
            time.sleep(0.2)
            return []

    tools = AgentTools(knowledge=SlowKnowledge(), timeouts={"knowledge_search": 0.05})
    start = time.time()
    result = tools.execute("analyst", "knowledge_search", {"query": "x"})
    elapsed = time.time() - start
    assert result.get("fatal") is True and result.get("error") == "F-320", result
    assert result.get("attempts") == 3, result  # timeout is retryable, then fatal
    assert elapsed < 2, elapsed

    class RawErrorWeb:
        def __init__(self):
            self.calls = 0

        def fetch(self, url):
            self.calls += 1
            raise OSError("raw network failure")

    raw_web = RawErrorWeb()
    raw = AgentTools(web=raw_web, timeouts={"web_fetch": 1}).execute(
        "analyst", "web_fetch", {"url": "https://example.invalid/x"})
    assert raw["fatal"] is True and raw["attempts"] == 3 and raw_web.calls == 3, raw

    start = time.time()
    try:
        run_python("while True:\n    pass", timeout=0.2)
        raise AssertionError("expected sandbox timeout")
    except AsaError as exc:
        assert exc.code == "F-320" and exc.detail.get("reason") == "TOOL_TIMEOUT"
    assert time.time() - start < 3

    tool = SandboxTool("boom", "import time\ntime.sleep(10)", timeout=0.2)
    try:
        tool.run({})
        raise AssertionError("expected sandbox timeout")
    except AsaError as exc:
        assert exc.code == "F-320"
    print("tool timeout/sandbox ok")


def test_audit_failure_never_passes_and_logs():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train, val = datasets(root)
        bad = "this is not json"
        provider = _fake_provider({
            "supervisor": [json.dumps(proposal())],
            "analyst": [json.dumps(space())],
            "evidence": [bad, bad],
            "method": [json.dumps(PASS)],
            "coordinator": [tool_call("run_analyst", instruction="design"),
                            tool_call("audit_space")],
        })
        cfg = RunConfig(name="audit-fail", workdir=root / "runs",
                        asset_out=root / "assets" / "audit-fail")
        try:
            run_pipeline(train, val, cfg, provider)
            raise AssertionError("expected audit failure")
        except AsaError as exc:
            assert exc.code == "F-320", exc
        flow_dirs = list((root / "runs" / "flows").iterdir())
        flow = read_json(flow_dirs[0] / "flow.json")
        assert flow["phase"] == "failed"
        assert not (flow_dirs[0] / "rounds").exists()
        events = [e["kind"] for e in flow["events"]]
        assert "session_failed" in events or "tool_failure" in events, events
        ev_text = (flow_dirs[0] / "sessions" / "evidence.jsonl").read_text()
        assert "failure" in ev_text and "F-040" in ev_text
        print("audit failure abort/log ok")


def _fake_provider(responses):
    from asa.llm.provider import FakeProvider
    return FakeProvider(responses)


def test_context_budget_compression_and_caps():
    big = {"findings": [{"id": f"f{i}", "severity": "high", "problem": "x" * 500,
                         "requiredFix": "y" * 500} for i in range(20)],
           "previous_space": {"plans": [{"id": f"p{i}", "features": "bandpower_meanstd",
                                         "feature_params": {"a": "b" * 500},
                                         "classifier": "hgb", "classifier_params": {},
                                         "rationale": "r" * 1000} for i in range(10)]},
           "task_card": {"task_id": "t", "classes": ["a", "b"],
                         "hypotheses": [{"id": f"h{i}", "statement": "s" * 1000}
                                        for i in range(10)]},
           "attempt_history": [{"round": i, "space_hash": f"h{i}", "plan_sigs": ["s1", "s2"],
                                "val_ba": 0.5, "verdict": "pass",
                                "findings_summary": "x" * 300} for i in range(20)]}
    budget = ContextBudget(window=3000)
    before = estimate_tokens(big)
    compressed, messages, report = budget.fit(big, [])
    after = estimate_tokens(compressed)
    assert after < before, (before, after)
    assert report["actions"], report
    assert len(compressed["findings"]) <= 8
    assert len(compressed["attempt_history"]) <= 10
    assert "rationale" not in json.dumps(compressed["previous_space"])
    assert len(compressed["task_card"]["hypotheses"]) <= 20

    session = AgentSession("analyst", _fake_provider({"analyst": ["{}"]}),
                           "ROLE: analyst", Path(tempfile.mkdtemp()) / "t.jsonl")
    many = {"results": [{"id": f"k{i}", "statement": "x" * 2000} for i in range(10)]}
    capped = session._cap_tool_result("knowledge_search", many)
    assert len(json.loads(capped)["results"]) == 5
    content = "c" * 9000
    capped = session._cap_tool_result("web_fetch", {"content": content})
    assert len(json.loads(capped)["content"]) <= 8001
    print("context compression/caps ok")


def test_dedup_and_duplicate_flow():
    a = {"schema": "asa.candidate_space/v1", "plans": [
        {"id": "p1", "features": "bandpower_meanstd", "feature_params": {},
         "classifier": "hgb", "classifier_params": {}, "rationale": "one"}]}
    b = {"schema": "asa.candidate_space/v1", "plans": [
        {"id": "p1", "features": "bandpower_meanstd", "feature_params": {},
         "classifier": "hgb", "classifier_params": {}, "rationale": "different prose"}]}
    assert space_hash(a) == space_hash(b)
    assert plan_sigs(a) == plan_sigs(b)
    hist = [{"round": 1, "space_hash": space_hash(a), "plan_sigs": plan_sigs(a),
             "val_ba": 0.7, "verdict": "pass", "findings_summary": ""}]
    assert is_duplicate(b, hist)[0] is True
    assert findings_summary([{"severity": "high", "problem": "p"}])

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train, val = datasets(root)
        # same space twice then a different one
        space2 = {"schema": "asa.candidate_space/v1",
                  "selection_rule": {"fitted_on": "train only", "procedure": "inner CV",
                                     "primary_metric": "balanced_accuracy",
                                     "tie_break": "worst fold"},
                  "plans": [
                      {"id": "p2", "features": "bandpower5", "feature_params": {},
                       "classifier": "logreg", "classifier_params": {"C": 1.0},
                       "hypothesis_id": "H2", "rationale": "new",
                       "expected_direction": "higher alpha",
                       "falsification": "BA at baseline"}]}
        coord = [tool_call("run_analyst", instruction="design"),
                 tool_call("run_analyst", instruction="try again"),
                 tool_call("run_analyst", instruction="different"),
                 tool_call("audit_space"), tool_call("run_build"),
                 tool_call("finish"), json.dumps({"status": "done"})]
        provider = _fake_provider({
            "supervisor": [json.dumps(proposal())],
            "analyst": [json.dumps(space()), json.dumps(space()), json.dumps(space2)],
            "evidence": [json.dumps(PASS)], "method": [json.dumps(PASS)],
            "coordinator": coord,
        })
        cfg = RunConfig(name="dup-test", workdir=root / "runs",
                        asset_out=root / "assets" / "dup-test")
        res = run_pipeline(train, val, cfg, provider)
        flow = read_json(root / "runs" / "flows" / res["flow"] / "flow.json")
        kinds = [e["kind"] for e in flow["events"]]
        assert "duplicate_space" in kinds, kinds
        assert len([e for e in flow["events"] if e["kind"] == "audit"]) == 1
        print("duplicate flow ok")


def test_dedup_set_hash_only():
    """R99.3: only an identical canonical plan set is a duplicate (2026-12-02).

    The old rule also flagged any space whose plan signatures were a subset of
    history ("covered by history"), which rejected legitimate cross-space
    recombinations.
    """
    def plan(pid, feature="bandpower_meanstd", clf="hgb"):
        return {"id": pid, "features": feature, "feature_params": {},
                "classifier": clf, "classifier_params": {},
                "rationale": "text is not hashed", "hypothesis_id": "H2"}

    p1, p2, p3 = plan("p1"), plan("p2", "bandpower5", "logreg"), plan("p3")
    space12 = {"schema": "asa.candidate_space/v1", "plans": [p1, p2]}
    exact_reordered = {"schema": "asa.candidate_space/v1",
                       "plans": [dict(p2, rationale="rephrased"),
                                 dict(p1, expected_direction="x")]}
    subset = {"schema": "asa.candidate_space/v1", "plans": [p1]}
    superset = {"schema": "asa.candidate_space/v1", "plans": [p1, p2, p3]}
    recombined = {"schema": "asa.candidate_space/v1", "plans": [p1, p3]}

    hist12 = [{"round": 1, "space_hash": space_hash(space12),
               "plan_sigs": plan_sigs(space12), "val_ba": 0.7,
               "verdict": "pass", "findings_summary": ""}]

    # exact canonical set (ordering/rationale free) -> duplicate
    assert space_hash(exact_reordered) == space_hash(space12)
    assert is_duplicate(exact_reordered, hist12) == (True, "same space hash")

    # subsets / supersets / cross-space recombinations are new spaces
    assert space_hash(subset) != space_hash(space12)
    assert is_duplicate(subset, hist12)[0] is False
    assert is_duplicate(superset, hist12)[0] is False
    hist_p1 = [{"round": 1, "space_hash": space_hash({"plans": [p1]}),
                "plan_sigs": plan_sigs({"plans": [p1]})}]
    hist_p3 = [{"round": 2, "space_hash": space_hash({"plans": [p3]}),
                "plan_sigs": plan_sigs({"plans": [p3]})}]
    # every signature is known, but no single historical space equals {p1,p3}
    assert set(plan_sigs(recombined)) <= set(plan_sigs({"plans": [p1, p3]}))
    assert is_duplicate(recombined, hist_p1 + hist_p3)[0] is False

    # an empty-plan space must not crash or count as duplicate of anything
    assert is_duplicate({"plans": []}, hist12)[0] is False
    print("dedup set-hash semantics ok: exact duplicate only, recombination allowed")


def test_three_duplicates_stop_optimization():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train, val = datasets(root)
        coord = [tool_call("run_analyst", instruction="design"),
                 tool_call("run_analyst", instruction="again"),
                 tool_call("run_analyst", instruction="again2"),
                 tool_call("run_analyst", instruction="again3"),
                 tool_call("finish"),
                 json.dumps({"status": "failed"})]
        provider = _fake_provider({
            "supervisor": [json.dumps(proposal())],
            "analyst": [json.dumps(space()) for _ in range(4)],
            "coordinator": coord,
        })
        cfg = RunConfig(name="dup3-test", workdir=root / "runs",
                        asset_out=root / "assets" / "dup3-test")
        try:
            run_pipeline(train, val, cfg, provider)
            raise AssertionError("expected F-060")
        except AsaError as exc:
            assert exc.code == "F-060", exc
        flow_dirs = list((root / "runs" / "flows").iterdir())
        flow = read_json(flow_dirs[0] / "flow.json")
        dup_events = [e for e in flow["events"] if e["kind"] == "duplicate_space"]
        assert len(dup_events) == 3, dup_events
        assert flow["phase"] == "failed"
        print("three duplicates stop ok")


def test_session_failed_and_flow_event_f320():
    from asa.agents.runtime import FlowRuntime
    from asa.core.flow import Flow

    calls = []

    def always_503(body):
        calls.append(1)
        raise _http_error(503)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        provider = ChatProvider("k", transport=always_503, retry_delay=0)
        flow = Flow(root / "flows")
        fr = FlowRuntime(flow, provider)
        session = fr.open_session("supervisor")
        try:
            fr.submit(session, {"data_facts": {}})
            raise AssertionError("expected F-320")
        except AsaError as exc:
            assert exc.code == "F-320"
        assert len(calls) == 4
        record = fr.sessions[session.session_id]
        assert record.state == "failed", record.state
        kinds = [e["kind"] for e in flow.data["events"]]
        assert "session_failed" in kinds, kinds
        text = (flow.dir / "sessions" / "supervisor.jsonl").read_text()
        assert "failure" in text and "F-320" in text
        fr.cancel("test")
    print("session failed/F-320 ok")


def test_final_json_repair_and_tool_limits():
    from asa.llm.provider import FakeProvider

    with tempfile.TemporaryDirectory() as tmp:
        provider = FakeProvider({"analyst": ["not json", '{"ok": true}']})
        session = AgentSession("analyst", provider, "ROLE: analyst", Path(tmp) / "t.jsonl")
        assert session.ask({"x": 1}) == {"ok": True}
        assert "raw_repair" in (Path(tmp) / "t.jsonl").read_text()

        calls = []

        def flaky(args):
            calls.append(1)
            return {"ok": True}

        tools = AgentTools(custom_tools={"flaky": flaky})
        provider2 = FakeProvider({"analyst": [{
            "content": None,
            "tool_calls": [{"id": f"c{i}", "name": "flaky", "arguments": {}} for i in range(13)],
        }]})
        session2 = AgentSession("analyst", provider2, "ROLE: analyst", Path(tmp) / "t2.jsonl",
                                max_tool_calls=12)
        try:
            session2.ask_loop({"x": 1}, tools.definitions("analyst"), tools)
            raise AssertionError("expected tool call limit")
        except AsaError as exc:
            assert exc.code == "F-320" and exc.detail.get("reason") == "TOOL_CALL_LIMIT"
        assert len(calls) == 12

        # permission and always-retryable failures are immediate/terminal
        denied = tools.execute("method", "web_search", {"query": "x"})
        assert denied["fatal"] and denied["attempts"] == 0
        attempts = []

        def always_retry(args):
            attempts.append(1)
            return {"error": "transient", "retryable": True, "fatal": False}

        tools2 = AgentTools(custom_tools={"retry": always_retry})
        final = tools2.execute("analyst", "retry", {})
        assert final["fatal"] and final["attempts"] == 3 and len(attempts) == 3
        assert AgentTools().timeouts["knowledge_search"] == 5.0
        assert AgentTools().timeouts["web_search"] == 30.0
    print("json repair/tool limits ok")


def main():
    test_provider_retry_then_success()
    test_provider_exhaustion_f320_and_4xx_no_retry()
    test_provider_context_error_compresses_retry()
    test_provider_effort_vocabulary_and_422_fallback()
    test_web_tools_reject_invalid_arguments_without_fatal()
    test_web_fetch_404_is_non_fatal()
    test_tool_retry_and_fatal()
    test_builtin_tool_timeout_and_sandbox()
    test_audit_failure_never_passes_and_logs()
    test_session_failed_and_flow_event_f320()
    test_final_json_repair_and_tool_limits()
    test_context_budget_compression_and_caps()
    test_dedup_and_duplicate_flow()
    test_dedup_set_hash_only()
    test_three_duplicates_stop_optimization()
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
