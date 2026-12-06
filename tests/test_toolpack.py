"""Tool pack / asset tool fields / tool telemetry acceptance tests (R65/R67/R72/R73/R77/R79/R80).

Run as a script (no pytest dependency):
    ../.venv-analysis/bin/python tests/test_toolpack.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.agents import sandbox  # noqa: E402
from asa.agents.toolpack import MethodAuditor, ToolPack  # noqa: E402
from asa.core.asset import load_asset  # noqa: E402
from asa.core.build import BuildSpec, Plan, build_asset_manual  # noqa: E402
from asa.core.hashing import sha256_canonical  # noqa: E402
from asa.core.readers import read_dataset  # noqa: E402
from asa.core.telemetry import collect, write_telemetry  # noqa: E402

TOOL_YAML = """\
id: zscore_channels
version: 1.0.0
kind: preprocessing
entrypoint: tool.py
license: MIT
provenance:
  author: test-suite
  source: unit-test
dependencies:
  - numpy
"""

TOOL_PY = '''\
"""Per-channel z-score (sandbox-safe, deterministic)."""
import numpy as np


def apply(windows, params=None):
    X = np.asarray(windows, dtype=np.float64)
    mean = X.mean(axis=-1, keepdims=True)
    std = X.std(axis=-1, keepdims=True)
    return (X - mean) / (std + 1e-12)


if __name__ == "__main__":
    import json
    print(json.dumps({"ok": True, "shape": list(apply(ARGS["x"]).shape)}))
'''

TEST_TOOL_PY = '''\
import json
import numpy as np
from tool import apply

X = np.asarray([[[1.0, -1.0, 1.0, -1.0], [2.0, 0.0, 2.0, 0.0]]])
out = apply(X)
assert out.shape == X.shape, out.shape
assert abs(float(np.abs(out.mean(axis=-1)).max())) < 1e-9
assert abs(float(out.std(axis=-1).mean() - 1.0)) < 1e-6
print(json.dumps({"ok": True, "shape": list(out.shape)}))
'''

SCHEMA_JSON = json.dumps({
    "input": {"type": "array", "items": {"type": "number"}},
    "output": {"type": "array", "items": {"type": "number"}},
})


def make_package(root: Path, *, tool_py: str = TOOL_PY, omit: tuple = ()) -> Path:
    pkg = root / "zscore_channels"
    pkg.mkdir(parents=True, exist_ok=True)
    files = {
        "tool.yaml": TOOL_YAML,
        "tool.py": tool_py,
        "schema.json": SCHEMA_JSON,
        "test_tool.py": TEST_TOOL_PY,
        "README.md": "# zscore_channels\n\nPer-channel z-score used by the test suite.\n",
    }
    for name, text in files.items():
        if name in omit:
            continue
        (pkg / name).write_text(text, encoding="utf-8")
    return pkg


def test_author_audit_register_version() -> None:
    print("[R72 authored tool: audit -> register -> immutable version]")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tools_root = root / "tools"
        pkg = make_package(root / "stage")
        pack = ToolPack(tools_root)
        res = pack.submit(pkg)
        assert res["status"] == "registered", res
        assert res["rounds"] == 1 and len(res["sha256"]) == 64, res
        assert res["version"] == "1.0.0"
        record = pack.get("zscore_channels")
        assert record["frozen"] is True and record["sha256"] == res["sha256"]
        assert (tools_root / "zscore_channels" / "tool.py").is_file()
        registry = json.loads((tools_root / "registry.json").read_text(encoding="utf-8"))
        assert registry["schema"] == "asa.tool_registry/v1"
        entry = registry["tools"]["zscore_channels"]
        assert entry["version"] == "1.0.0" and entry["kind"] == "preprocessing"
        assert entry["license"] == "MIT" and entry["versions"][0]["sha256"] == res["sha256"]
        # same package again -> frozen/no-op, never a second version
        again = pack.submit(pkg)
        assert again["status"] == "exists" and again["registered"] is False, again
        assert pack.get("zscore_channels")["sha256"] == res["sha256"]
        # changed content -> new version, previous version archived
        pkg2 = make_package(root / "stage2", tool_py=TOOL_PY + "\n# revision 2\n")
        newer = pack.submit(pkg2)
        assert newer["status"] == "versioned", newer
        assert newer["version"] == "1.0.1" and newer["sha256"] != res["sha256"]
        assert newer["archive"] and Path(newer["archive"]).is_dir()
        old_copy = Path(newer["archive"]) / "tool.py"
        assert old_copy.is_file() and "revision 2" not in old_copy.read_text(encoding="utf-8")
        assert pack.get("zscore_channels")["previous_version"] == "1.0.0"
        versions = [v["version"] for v in pack.get("zscore_channels")["versions"]]
        assert versions == ["1.0.0", "1.0.1"], versions
        # sandbox execution of the registered tool
        out = pack.run_tool("zscore_channels", {"x": [[[1.0, -1.0, 1.0, -1.0]]]})
        assert out["ok"] and out["result"] == {"ok": True, "shape": [1, 1, 4]}, out
        print(f"  registered v{newer['version']}, archived v1, sandbox run ok")


def test_agent_tools_submission_bridge() -> None:
    print("[R72 AgentTools.request_new_tool -> authored package audit/register]")
    from asa.agents.tools import AgentTools
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pack = ToolPack(root / "tools")
        tools = AgentTools(toolpack=pack, data_root=root / "data")
        pkg = make_package(root / "stage")
        res = tools.execute("supervisor", "request_new_tool",
                            {"name": "zscore_channels", "reason": "test",
                             "package_dir": str(pkg)})
        assert res["status"] == "registered" and res["attempts"] == 1, res
        bad = make_package(root / "bad", tool_py=TOOL_PY + "\nimport socket\n")
        rej = tools.execute("supervisor", "request_new_tool",
                            {"name": "zscore_channels", "package_dir": str(bad)})
        assert rej["status"] == "rejected" and rej["registered"] is False, rej
        assert rej["findings"] and rej["attempts"] == 1, rej
        print(f"  registered via AgentTools; rejected with {len(rej['findings'])} findings")


def test_audit_rejects_bad_packages() -> None:
    print("[R72 Method Auditor: reject findings + max 3 rounds + cold-build]")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pack = ToolPack(root / "tools")
        bad = make_package(root / "bad",
                           tool_py=TOOL_PY + "\nimport socket\n", omit=("README.md",))
        res = pack.submit(bad)
        assert res["status"] == "rejected" and res["registered"] is False, res
        assert res["rounds"] == 1 and res["findings"]
        codes = {f["id"] for f in res["findings"]}
        assert "T-002" in codes and "T-014" in codes, codes
        assert not pack.has("zscore_channels")
        assert not (root / "tools" / "zscore_channels").exists()
        # R77: loading existing asset weights is rejected (cold build only)
        weights = make_package(root / "weights",
                               tool_py=TOOL_PY + "\nimport joblib\njoblib.load('asset.joblib')\n")
        wres = pack.submit(weights)
        assert wres["status"] == "rejected"
        assert any("cold build" in f["problem"] for f in wres["findings"]), wres
        # max 3 audit rounds with a revision callback that never fixes it
        class AlwaysReject(MethodAuditor):
            def __init__(self):
                super().__init__(run_tests=False)
                self.calls = 0

            def audit(self, pkg):
                self.calls += 1
                return {"schema": "asa.tool_audit/v1", "verdict": "reject",
                        "tool": pkg["id"],
                        "findings": [{"id": "T-900", "severity": "high",
                                      "problem": "still broken",
                                      "requiredFix": "fix it"}]}

        aud = AlwaysReject()
        capped = pack.submit(make_package(root / "stage3"), auditor=aud, max_rounds=5,
                             revise=lambda pkg, findings, round_no: pkg["root"])
        assert capped["status"] == "rejected" and capped["rounds"] == 3, capped
        assert aud.calls == 3, aud.calls
        print("  reject findings ok, weights rejected, 3-round cap enforced")


def test_sandbox_guards() -> None:
    print("[R72 sandbox: no network/subprocess, read-only data dir, resource limits]")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pkg = make_package(root / "pkg")
        ok = sandbox.run_python("print('hello')", cwd=pkg, guard=True, timeout=10)
        assert ok["ok"] and ok["guarded"] and "hello" in ok["stdout"], ok
        net = sandbox.run_python("import socket\nsocket.socket()", cwd=pkg, guard=True, timeout=10)
        assert not net["ok"] and "network" in net["stderr"], net
        proc = sandbox.run_python("import subprocess\nsubprocess.run(['true'])",
                                  cwd=pkg, guard=True, timeout=10)
        assert not proc["ok"] and "subprocess" in proc["stderr"], proc
        write = sandbox.run_python("open('escape.txt', 'w').write('x')", cwd=pkg,
                                   guard=True, timeout=10)
        assert not write["ok"] and "write" in write["stderr"], write
        assert not (pkg / "escape.txt").exists()
        secret = root / "outside.txt"
        secret.write_text("secret", encoding="utf-8")
        read = sandbox.run_python(f"print(open({str(secret)!r}).read())", cwd=pkg,
                                  guard=True, timeout=10)
        assert not read["ok"] and "read" in read["stderr"], read
        scratch = root / "scratch"
        allowed = sandbox.run_python(
            f"open({str(scratch / 'ok.txt')!r}, 'w').write('hi')", cwd=pkg,
            guard=True, timeout=10, scratch=scratch)
        assert allowed["ok"] and (scratch / "ok.txt").read_text(encoding="utf-8") == "hi", allowed
        try:
            sandbox.run_python("while True:\n    pass", cwd=pkg, guard=True, timeout=0.3)
            raise AssertionError("expected guarded timeout")
        except Exception as exc:  # AsaError
            assert getattr(exc, "code", None) == "F-320", exc
        print("  network/subprocess/write/read guards + timeout ok")


def _signal(rng, label: int, n_channels=4, n_times=600, sfreq=200.0):
    t = np.arange(n_times) / sfreq
    amp = 3.0 if int(label) else 0.5
    return amp * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 1, (n_channels, n_times))


def make_npz(path: Path, subjects=("S000", "S001", "S002"), per_subject=2, seed=0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    X, y, sub = [], [], []
    for s in subjects:
        for k in range(per_subject):
            label = k % 2
            X.append(_signal(rng, label))
            y.append(label)
            sub.append(s)
    np.savez(path, X=np.stack(X), labels=np.array(y), subjects=np.array(sub), sfreq=200.0,
             unit_ids=np.array([f"{s}_r{k}" for s in subjects for k in range(per_subject)]))


def test_asset_tool_and_weights_fields() -> None:
    print("[R73/R67 asset: method.tools sha256, weights_summary, version suffix, legacy load]")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        train, val = root / "train.npz", root / "val.npz"
        make_npz(train, subjects=("S0", "S1", "S2"))
        make_npz(val, subjects=("S3", "S4"), seed=1)
        plan = [Plan("bp-logreg", "bandpower_meanstd", {}, "logreg", {"C": 1.0})]
        out = root / "assets" / "demo-v2"
        res = build_asset_manual(train, val, out, BuildSpec(name="demo", plans=plan))
        raw = json.loads(Path(res["asset_path"]).read_text(encoding="utf-8"))
        assert raw["version"] == "1.0.1", raw["version"]  # -v2 suffix -> 1.0.1
        tools = raw["method"]["tools"]
        assert [t["id"] for t in tools] == ["bandpower_meanstd", "logreg", "balanced_accuracy"]
        for entry in tools:
            assert entry["kind"] in ("feature", "classifier", "metric"), entry
            assert entry["version"] == "1.0.0" and len(entry["sha256"]) == 64, entry
            assert isinstance(entry["params"], dict), entry
        fitted = raw["fitted"]
        assert fitted["model_sha256"] == fitted["weights_sha256"] and len(fitted["model_sha256"]) == 64
        summary = fitted["weights_summary"]
        assert summary["model_class"] == "LogisticRegression", summary
        assert summary["n_params"] > 0 and summary["n_layers"] >= 1
        assert summary["feature_dim"] == raw["method"]["feature_dim"] > 0
        assert summary["classes"] and summary["n_classes"] == len(summary["classes"])
        assert summary["weights_sha256"] == fitted["model_sha256"]
        prov = raw["provenance"]
        assert prov["asset_version"] == "1.0.1" and prov["version_suffix"] == "-v2"
        assert prov["python_version"] and prov["platform"]
        assert set(prov["tool_versions"]) == {"bandpower_meanstd", "logreg", "balanced_accuracy"}
        body = {k: v for k, v in raw.items() if k != "hashes"}
        assert raw["hashes"]["asset_sha256"] == sha256_canonical(body)
        # Asset helper properties
        asset = load_asset(out)
        assert [t["id"] for t in asset.method_tools] == [t["id"] for t in tools]
        assert asset.weights_summary["feature_dim"] == asset.feature_dim
        assert asset.fitted["model_sha256"] == asset.model_sha256
        # R77 cold build: no pre-existing asset was read; only the new output exists
        assert sorted(p.name for p in (root / "assets").iterdir()) == ["demo-v2"]
        # Legacy asset.json with no tools/weights fields still loads (backward compat)
        legacy = root / "legacy"
        legacy.mkdir()
        (legacy / "model.joblib").write_bytes(b"dummy-model")
        (legacy / "asset.json").write_text(json.dumps({
            "schema_version": "asa.asset/v1", "asset_id": "legacy", "version": "1.0.0",
            "asset_class": "full",
            "task": {"labels": {"0": "0", "1": "1"}},
            "method": {"features": "bandpower_meanstd", "feature_dim": 11},
            "preprocessing": {"spec": {}},
            "fitted": {"model_file": "model.joblib"},
        }), encoding="utf-8")
        old = load_asset(legacy)
        assert old.method_tools == [] and old.weights_summary == {}
        assert old.fitted["model_file"] == "model.joblib" and old.feature_dim == 11
        print(f"  asset v1.0.1, {len(tools)} tool refs, weights_summary ok, legacy load ok")


def test_per_tool_telemetry() -> None:
    print("[R79 per-tool counts/latency + tool registry in telemetry]")
    with tempfile.TemporaryDirectory() as tmp:
        flow_dir = Path(tmp) / "flow-1"
        (flow_dir / "sessions").mkdir(parents=True)
        (flow_dir / "tools").mkdir()
        registry = {
            "schema": "asa.tool_registry/v1",
            "tools": {"zscore_channels": {
                "id": "zscore_channels", "kind": "preprocessing", "version": "1.0.1",
                "sha256": "a" * 64, "entrypoint": "tool.py", "frozen": True, "license": "MIT",
            }},
        }
        (flow_dir / "tools" / "registry.json").write_text(json.dumps(registry), encoding="utf-8")
        flow = {"schema": "asa.flow/v1", "flow_id": "flow-1", "phase": "done",
                "created_at": "2026-12-01T10:00:00+00:00", "events": [], "sessions": {}}
        (flow_dir / "flow.json").write_text(json.dumps(flow), encoding="utf-8")

        def row(ts, kind, payload, role="supervisor"):
            return {"ts": ts, "role": role, "session_id": "s1", "kind": kind, "payload": payload}

        rows = [
            row("2026-12-01T10:00:00+00:00", "step", {"tool_calls": [
                {"name": "knowledge_search", "arguments": "{}"},
                {"name": "web_search", "arguments": "{}"}]}),
            row("2026-12-01T10:00:02+00:00", "tool_result",
                {"name": "knowledge_search", "result": {"results": []}}),
            row("2026-12-01T10:00:05+00:00", "tool_result",
                {"name": "web_search", "result": {"results": []}}),
            row("2026-12-01T10:01:00+00:00", "step", {"tool_calls": [
                {"name": "knowledge_search", "arguments": "{\"query\": \"eeg\"}"}]}),
            row("2026-12-01T10:01:09+00:00", "tool_result",
                {"name": "knowledge_search", "result": {"results": []}}),
            row("2026-12-01T10:02:00+00:00", "step", {"tool_calls": [
                {"name": "zscore_channels", "arguments": "{}"}]}),
            row("2026-12-01T10:02:04+00:00", "tool_result",
                {"name": "zscore_channels", "result": {"ok": True}}),
        ]
        (flow_dir / "sessions" / "supervisor.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        rep = collect(flow_dir)
        by_tool = rep["tool_calls"]["by_tool"]
        assert by_tool["knowledge_search"]["attempted"] == 2
        assert by_tool["knowledge_search"]["succeeded"] == 2
        assert by_tool["knowledge_search"]["latency_s"] == 11.0
        assert by_tool["knowledge_search"]["latency_samples"] == 2
        assert by_tool["knowledge_search"]["latency_avg_s"] == 5.5
        assert by_tool["web_search"]["latency_s"] == 5.0
        assert by_tool["web_search"]["latency_samples"] == 1
        assert by_tool["zscore_channels"]["latency_s"] == 4.0
        assert by_tool["zscore_channels"]["succeeded"] == 1
        assert rep["tool_calls"]["latency"]["by_tool"]["knowledge_search"]["samples"] == 2
        assert rep["tool_calls"]["latency"]["total_s"] == 20.0
        assert rep["tool_registry"]["tools"][0]["id"] == "zscore_channels"
        assert rep["tool_registry"]["tools"][0]["version"] == "1.0.1"
        assert rep["tool_registry"]["tools"][0]["sha256"] == "a" * 64
        # The seven agreed metrics are unchanged and remain per-flow.
        for key in ("task_success", "avg_steps", "tool_call_success_rate",
                    "repeated_actions", "evidence_citation_accuracy",
                    "high_risk_action_interception_rate", "cost_usd", "latency_s"):
            assert key in rep, key
        out = write_telemetry(flow_dir)
        assert Path(out["path"]) == flow_dir / "telemetry.json"
        assert not (flow_dir.parent / "telemetry.json").exists()  # no global metrics
        print("  counts/latency isolated per tool; registry embedded; no global write")


def main() -> int:
    test_author_audit_register_version()
    test_agent_tools_submission_bridge()
    test_audit_rejects_bad_packages()
    test_sandbox_guards()
    test_asset_tool_and_weights_fields()
    test_per_tool_telemetry()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
