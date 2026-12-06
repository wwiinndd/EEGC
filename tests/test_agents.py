"""Agent/orchestrator smoke test with FakeProvider."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.agents.orchestrator import RunConfig, run_pipeline  # noqa: E402
from asa.core.readers import Dataset, read_dataset  # noqa: E402
from asa.llm.provider import FakeProvider  # noqa: E402


def make_npz(path: Path):
    rng = np.random.default_rng(0)
    X, y, sub = [], [], []
    for s in range(12):
        for k in range(3):
            label = (s + k) % 2
            t = np.arange(600) / 200.0
            amp = 3.0 if label else 0.4
            X.append(amp * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 1, (4, 600)))
            y.append(label)
            sub.append(f"S{s:03d}")
    np.savez(path, X=np.stack(X), labels=np.array(y), subjects=np.array(sub), sfreq=200.0)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_npz(root / "all.npz")
        ds = read_dataset(root / "all.npz")
        train = Dataset([u for u in ds.units if u.subject < "S008"], ds.source_format, ds.sfreq)
        val = Dataset([u for u in ds.units if u.subject >= "S008"], ds.source_format, ds.sfreq)

        proposal = {"task_card": {"task_id": "t1", "dataset": "synthetic", "task_family": "test",
                                  "classes": ["0", "1"], "unit": "trial", "data_facts": {},
                                  "hypotheses": [
                                      {"id": "H1", "kind": "preprocessing",
                                       "statement": "bandpass/notch remove drift",
                                       "falsification": "no attenuation"},
                                      {"id": "H2", "kind": "feature",
                                       "statement": "bandpower separates classes",
                                       "direction": "higher alpha for class 1",
                                       "falsification": "BA at baseline"}]},
                    "preprocessing": {"bandpass": [0.1, 40.0], "notch": 50.0, "resample_hz": None,
                                      "window_s": None, "step_s": None,
                                      "unit_mapping": {"unit": "trial", "array": "single"}}}
        rule = {"fitted_on": "train only", "procedure": "inner CV",
                "primary_metric": "balanced_accuracy", "tie_break": "worst fold"}
        def _space(pid, feat, clf, cparams):
            return {"schema": "asa.candidate_space/v1", "selection_rule": rule, "plans": [
                {"id": pid, "features": feat, "feature_params": {},
                 "classifier": clf, "classifier_params": cparams, "hypothesis_id": "H2",
                 "rationale": "test", "expected_direction": "higher alpha",
                 "falsification": "BA at baseline"}]}
        space = _space("p1", "bandpower_meanstd", "hgb", {})
        space2 = _space("p2", "bandpower5", "logreg", {"C": 1.0})
        pass_v = {"verdict": "pass", "findings": []}

        def call(name, **args):
            return {"content": None, "tool_calls": [{"id": None, "name": name, "arguments": args}]}

        coordinator = [
            call("run_analyst", instruction="design"),
            call("audit_space"),
            call("run_build"),
            call("run_analyst", instruction="optimize"),
            call("audit_space"),
            call("run_build"),
            call("finish"),
            json.dumps({"status": "done"}),
        ]
        provider = FakeProvider({
            "supervisor": [json.dumps(proposal)],
            "analyst": [json.dumps(space), json.dumps(space2)],
            "evidence": [json.dumps(pass_v), json.dumps(pass_v), json.dumps(pass_v)],
            "method": [json.dumps(pass_v), json.dumps(pass_v), json.dumps(pass_v)],
            "coordinator": coordinator,
        })
        cfg = RunConfig(name="agent-test", workdir=root / "runs", asset_out=root / "assets" / "agent-test", auto_rounds=1)
        res = run_pipeline(train, val, cfg, provider)
        print("pipeline ok:", res["asset"], "BA", round(res["ba"], 3), "rounds", len(res["rounds"]))
        assert Path(res["asset"]).joinpath("asset.json").exists()
        assert res["ba"] > 0.5
        assert len(res["rounds"]) >= 1
    print("ALL OK")


if __name__ == "__main__":
    raise SystemExit(main())
