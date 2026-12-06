"""UI/service split protocol tests (t26; run as a script).

Covers the build-page protocol contract: manual(train+val), kfold(one root+k+seed)
and LOSO(one root) -> split_plan freeze/evaluation_kind/OOF, no val path needed for
CV modes, and invalid combinations returning structured errors without crashing.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True

from asa.core.readers import read_dataset  # noqa: E402
from asa.core.split_plan import verify_split_plan  # noqa: E402
from asa.llm.provider import FakeProvider  # noqa: E402
from asa.ui.service import AppService  # noqa: E402


def signal(rng, label, n_times=400, sfreq=200.0):
    t = np.arange(n_times) / sfreq
    amp = 2.5 if int(label) else 0.5
    return amp * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 1, (4, n_times))


def make_npz(path: Path, *, subjects=6, per_subject=3, label_fn=None) -> Path:
    rng = np.random.default_rng(0)
    X, y, s, ids = [], [], [], []
    for i in range(subjects):
        for k in range(per_subject):
            label = label_fn(i, k) if label_fn else (k % 2)
            X.append(signal(rng, label))
            y.append(int(label))
            s.append(f"S{i:03d}")
            ids.append(f"S{i:03d}_r{k}")
    np.savez(path, X=np.stack(X), labels=np.array(y), subjects=np.array(s),
             sfreq=200.0, unit_ids=np.array(ids))
    return path


def subset_npz(src: Path, dst: Path, predicate) -> Path:
    d = np.load(src)
    mask = np.array([predicate(str(s)) for s in d["subjects"]])
    kwargs = {k: d[k][mask] for k in ("X", "labels", "subjects", "unit_ids")}
    kwargs["sfreq"] = d["sfreq"]
    np.savez(dst, **kwargs)
    return dst


def fake_factory():
    proposal = {
        "task_card": {
            "task_id": "t1", "dataset": "d", "task_family": "f", "classes": ["0", "1"],
            "unit": "trial", "data_facts": {}, "hypotheses": [
                {"id": "H1", "kind": "preprocessing", "statement": "filters clean signal",
                 "falsification": "no attenuation"},
                {"id": "H2", "kind": "feature", "statement": "bandpower separates",
                 "direction": "higher alpha", "falsification": "BA at baseline"},
            ],
        },
        "preprocessing": {
            "bandpass": [0.1, 40.0], "notch": 50.0, "resample_hz": None,
            "window_s": None, "step_s": None,
            "unit_mapping": {"unit": "trial", "array": "single"},
        },
    }
    space = {
        "schema": "asa.candidate_space/v1",
        "selection_rule": {"fitted_on": "train only", "procedure": "inner CV",
                           "primary_metric": "balanced_accuracy", "tie_break": "worst fold"},
        "plans": [{"id": "p1", "features": "bandpower_meanstd", "feature_params": {},
                   "classifier": "hgb", "classifier_params": {}, "hypothesis_id": "H2",
                   "rationale": "x", "expected_direction": "higher alpha",
                   "falsification": "BA at baseline"}],
    }
    ok = {"verdict": "pass", "findings": []}

    def call(name, **args):
        return {"content": None, "tool_calls": [{"id": None, "name": name, "arguments": args}]}

    coord = [call("run_analyst", instruction="design"), call("audit_space"),
             call("run_build"), call("finish"), json.dumps({"status": "done"})] * 2
    return FakeProvider({
        "supervisor": [json.dumps(proposal), json.dumps(proposal)],
        "analyst": [json.dumps(space), json.dumps(space)],
        "evidence": [json.dumps(ok), json.dumps(ok)],
        "method": [json.dumps(ok), json.dumps(ok)],
        "coordinator": coord,
    })


def run_build(svc: AppService, req: dict, timeout=300.0) -> dict:
    started = svc.build(req)
    if not started.get("ok"):
        return started
    deadline = time.time() + timeout
    state = None
    while time.time() < deadline:
        state = svc.state()
        if state["status"] in ("done", "error", "interrupted"):
            return state
        time.sleep(0.05)
    raise AssertionError(f"build timed out: {state}")


def plan_for(root: Path, flow_id: str) -> dict:
    path = root / "runs" / "flows" / flow_id / "split" / "split_plan.json"
    assert path.exists(), f"split_plan missing: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def asset_for(root: Path, name: str) -> dict:
    path = root / "assets" / name / "asset.json"
    assert path.exists(), f"asset missing: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        svc = AppService(root / "config.json", provider_factory=lambda *a, **k: fake_factory())
        svc.save_settings({"data_root": str(root), "api_key": "x", "auto_approve": True})
        full = make_npz(root / "full.npz")
        train = subset_npz(full, root / "train.npz", lambda s: s < "S004")
        val = subset_npz(full, root / "val.npz", lambda s: s >= "S004")

        # manual: two paths, holdout split plan
        state = run_build(svc, {"split_mode": "manual", "train": str(train),
                                "val": str(val), "name": "split-manual",
                                "auto_rounds": 0, "improvement": 0.01})
        assert state.get("status") == "done", state
        flow = state["flow_id"]
        path = root / "runs" / "flows" / flow / "split" / "split_plan.json"
        plan = plan_for(root, flow)
        verify_split_plan(path)
        assert plan["mode"] == "manual" and plan["evaluation_kind"] == "holdout", plan
        asset = asset_for(root, "split-manual")
        assert asset["validation"]["protocol"] == "holdout", asset["validation"]
        print("manual: two paths -> split_plan manual/holdout, holdout asset")

        # kfold: one dataset root + k/seed; no val path anywhere in the request
        state = run_build(svc, {"split_mode": "kfold", "data": str(full), "k": 2,
                                "seed": 3, "name": "split-kfold", "auto_rounds": 0,
                                "improvement": 0.01})
        assert state.get("status") == "done", state
        flow = state["flow_id"]
        path = root / "runs" / "flows" / flow / "split" / "split_plan.json"
        plan = plan_for(root, flow)
        verify_split_plan(path)
        assert plan["mode"] == "kfold" and plan["evaluation_kind"] == "cross_validation", plan
        assert plan["params"]["k"] == 2 and plan["params"]["seed"] == 3, plan["params"]
        assert plan["n_folds"] == 2, plan
        asset = asset_for(root, "split-kfold")
        assert asset["validation"]["protocol"] == "oof", asset["validation"]
        assert asset["validation"].get("evaluation_kind") == "cross_validation", asset["validation"]
        assert asset["validation"]["metrics"]["balanced_accuracy"] is not None, asset["validation"]
        print("kfold: single root + k/seed -> split_plan kfold/cross_validation, OOF asset")

        # LOSO: one dataset root only
        state = run_build(svc, {"split_mode": "loso", "data": str(full),
                                "name": "split-loso", "auto_rounds": 0, "improvement": 0.01})
        assert state.get("status") == "done", state
        flow = state["flow_id"]
        path = root / "runs" / "flows" / flow / "split" / "split_plan.json"
        plan = plan_for(root, flow)
        verify_split_plan(path)
        assert plan["mode"] == "loso" and plan["evaluation_kind"] == "cross_validation", plan
        assert plan["n_folds"] == len({u.subject for u in read_dataset(full).units}), plan
        asset = asset_for(root, "split-loso")
        assert asset["validation"]["protocol"] == "oof", asset["validation"]
        assert asset["validation"]["metrics"]["balanced_accuracy"] is not None, asset["validation"]
        print(f"LOSO: single root -> split_plan loso/cross_validation ({plan['n_folds']} folds), OOF asset")

        # invalid combinations: structured F-001/F-030, no crash, no build start
        res = svc.build({"split_mode": "kfold", "name": "bad-missing", "auto_rounds": 0})
        assert res["ok"] is False and res["code"] == "F-001", res
        assert "dataset path" in res["message"], res
        assert svc.state()["status"] == "error", svc.state()

        res = svc.build({"split_mode": "kfold", "data": str(full), "k": 99,
                         "name": "bad-k", "auto_rounds": 0})
        assert res["ok"] is False and res["code"] == "F-030", res
        assert res["detail"].get("reason") == "SPLIT_INFEASIBLE", res
        assert svc.state()["status"] == "error", svc.state()

        sparse = make_npz(root / "sparse.npz", subjects=4, per_subject=2,
                          label_fn=lambda i, k: 1 if i == 2 else 0)
        res = svc.build({"split_mode": "kfold", "data": str(sparse), "k": 2,
                         "name": "bad-classes", "auto_rounds": 0})
        assert res["ok"] is False and res["code"] in ("F-030", "F-031"), res
        assert svc.state()["status"] == "error", svc.state()
        print("invalid: missing path / k>subjects / class coverage -> structured errors")

        res = svc.build({"split_mode": "bogus", "name": "bad-mode", "auto_rounds": 0})
        assert res["ok"] is False and res["code"] == "F-001", res
        print("invalid: unknown split_mode -> F-001")
        # stop resident watchdog before the temp dir is removed
        try:
            svc.close()
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.2)
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
