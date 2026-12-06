"""Agent-pipeline preprocessing ledger + keep/clean finalization (R38/R42/R44).

The Supervisor's ``run_preprocessing`` tool executes through
``orchestrator.preprocessor`` -> ``core.preprocess.preprocess_dataset``.  These
tests run the real pipeline with a ``StorageManager`` and assert:

* the storage ledger receives ``start``/``create`` rows for the flow bundle;
* a successful flow records ``keep`` (default, same as the UI wizard) and the
  bundle stays on disk; ``keep_preprocess=False`` records ``cleanup`` and only
  that ledger path is removed;
* terminal failure never leaves a half-written bundle (whole dir removed);
* repeated finalization is idempotent and adds no duplicate rows.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.agents.orchestrator import RunConfig, run_pipeline  # noqa: E402
from asa.core.errors import AsaError  # noqa: E402
from asa.core.finalize import FlowFinalizer  # noqa: E402
from asa.core.flow import Flow  # noqa: E402
from asa.core.preprocess import preprocess_dataset  # noqa: E402
from asa.core.readers import Dataset, Unit, read_dataset  # noqa: E402
from asa.core.storage import StorageManager  # noqa: E402
from asa.llm.provider import FakeProvider  # noqa: E402
from asa.tools.preprocess import PreprocessSpec  # noqa: E402

PROPOSAL = {
    "task_card": {
        "task_id": "t1", "dataset": "synthetic", "task_family": "test",
        "classes": ["0", "1"], "unit": "trial", "data_facts": {},
        "hypotheses": [
            {"id": "H1", "kind": "preprocessing",
             "statement": "bandpass removes drift", "falsification": "no attenuation"},
            {"id": "H2", "kind": "feature",
             "statement": "bandpower separates classes", "direction": "higher alpha",
             "falsification": "BA at baseline"},
        ],
    },
    "preprocessing": {
        "bandpass": [0.1, 40.0], "notch": 50.0, "resample_hz": None,
        "window_s": None, "step_s": None,
        "unit_mapping": {"unit": "trial", "array": "single"},
    },
}
RULE = {"fitted_on": "train only", "procedure": "inner CV",
        "primary_metric": "balanced_accuracy", "tie_break": "worst fold"}
SPACE = {
    "schema": "asa.candidate_space/v1", "selection_rule": RULE,
    "plans": [{"id": "p1", "features": "bandpower_meanstd", "feature_params": {},
               "classifier": "hgb", "classifier_params": {}, "hypothesis_id": "H2",
               "rationale": "test", "expected_direction": "higher alpha",
               "falsification": "BA at baseline"}],
}
OK = {"verdict": "pass", "findings": []}


def _call(name: str, **args):
    return {"content": None, "tool_calls": [{"id": None, "name": name,
                                             "arguments": args}]}


def _provider() -> FakeProvider:
    coordinator = [
        _call("run_analyst", instruction="design"),
        _call("audit_space"),
        _call("run_build"),
        _call("finish"),
        json.dumps({"status": "done"}),
    ]
    return FakeProvider({
        "supervisor": [json.dumps(PROPOSAL)],
        "analyst": [json.dumps(SPACE)],
        "evidence": [json.dumps(OK)],
        "method": [json.dumps(OK)],
        "coordinator": coordinator,
    })


def _npz(path: Path) -> None:
    rng = np.random.default_rng(0)
    X, y, s = [], [], []
    for i in range(9):
        for k in range(3):
            label = (i + k) % 2
            t = np.arange(400) / 200.0
            X.append((2.0 if label else 0.5) * np.sin(2 * np.pi * 10 * t)[None, :]
                     + rng.normal(0, 1, (4, 400)))
            y.append(label)
            s.append(f"S{i:03d}")
    np.savez(path, X=np.stack(X), labels=np.array(y), subjects=np.array(s), sfreq=200.0)


def _datasets(root: Path):
    _npz(root / "all.npz")
    ds = read_dataset(root / "all.npz")
    train = Dataset([u for u in ds.units if u.subject < "S006"], ds.source_format, ds.sfreq)
    val = Dataset([u for u in ds.units if u.subject >= "S006"], ds.source_format, ds.sfreq)
    return train, val


def _rows(storage: StorageManager, flow_id: str, action: str) -> list[dict]:
    return [r for r in storage.ledger(flow_id=flow_id)
            if r.get("kind") == "preprocess" and r.get("action") == action]


def _run(root: Path, storage: StorageManager, name: str, keep: bool) -> str:
    train, val = _datasets(root)
    cfg = RunConfig(name=name, workdir=storage.root / "runs",
                    asset_out=storage.root / "assets" / name,
                    keep_preprocess=keep)
    res = run_pipeline(train, val, cfg, _provider(), storage=storage)
    return res["flow"]


def test_pipeline_keeps_bundle_by_default():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        storage = StorageManager(root / "data")
        flow_id = _run(root, storage, "keep-asset", keep=True)

        # ledger: start + create rows scoped to the flow, then the keep row.
        starts = _rows(storage, flow_id, "start")
        creates = _rows(storage, flow_id, "create")
        keeps = _rows(storage, flow_id, "keep")
        assert len(starts) == 1 and Path(starts[0]["path"]).name == "preprocess", starts
        assert len(creates) == 1 and creates[0]["status"] == "ok", creates
        assert len(keeps) == 1 and keeps[0]["path"] == creates[0]["path"], keeps
        assert starts[0]["spec_sha256"] and len(starts[0]["spec_sha256"]) == 64

        dirs = storage.preprocess_dirs(flow_id)
        assert len(dirs) == 1, dirs
        bundle = dirs[0]
        assert (bundle / "manifest.csv").is_file() and (bundle / "report.json").is_file()
        assert list(bundle.rglob("*.npz")), "keep_preprocess=True keeps the window data"
        marker = json.loads((storage.flow_dirs(flow_id)[0] / "finalized.json").read_text())
        assert marker["status"] == "done" and marker["keep_preprocess"] is True, marker
        assert marker["cleanup"] == "success"

        # idempotent: a second finalize keeps everything and writes no new rows.
        before = len(storage.ledger(flow_id=flow_id))
        again = FlowFinalizer(storage, flow_id).finalize("done")
        assert again["changed"] is False and again["idempotent"] is True
        assert again["deleted"] == []
        assert len(storage.ledger(flow_id=flow_id)) == before
        assert (bundle / "manifest.csv").is_file()
        print("pipeline keep default ok:", flow_id, "| start/create/keep rows |",
              "npz kept")
    return flow_id


def test_pipeline_cleanup_when_keep_false():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        storage = StorageManager(root / "data")
        flow_id = _run(root, storage, "clean-asset", keep=False)

        creates = _rows(storage, flow_id, "create")
        cleanups = _rows(storage, flow_id, "cleanup")
        assert len(creates) == 1 and creates[0]["status"] == "ok", creates
        assert len(cleanups) == 1 and cleanups[0]["reason"] == "build_succeeded", cleanups
        assert cleanups[0]["path"] == creates[0]["path"]
        assert storage.preprocess_dirs(flow_id) == [], "bundle must be removed"
        assert not (storage.flow_dirs(flow_id)[0] / "preprocess").exists()
        marker = json.loads((storage.flow_dirs(flow_id)[0] / "finalized.json").read_text())
        assert marker["keep_preprocess"] is False, marker
        # repeated finalize with the same flag is a no-op (no duplicate cleanup).
        again = FlowFinalizer(storage, flow_id).finalize("done", keep_preprocess=False)
        assert again["changed"] is False and again["idempotent"] is True
        assert len(_rows(storage, flow_id, "cleanup")) == 1
        print("pipeline keep=False ok:", flow_id, "| cleanup row | bundle removed")
    return flow_id


def test_failed_flow_removes_partial_bundle():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        storage = StorageManager(root / "data")
        flow = Flow(storage.root / "runs" / "flows")
        flow.data["phase"] = "build"
        flow.data["keep_preprocess"] = True  # failure must ignore the keep flag
        flow.save()
        bundle = flow.dir / "preprocess"
        (bundle / "preprocessed").mkdir(parents=True)
        (bundle / "preprocessed" / "u0.npz").write_bytes(b"partial")
        (bundle / "manifest.csv").write_text("unit_id,npz\n", encoding="utf-8")
        (bundle / "report.json").write_text('{"schema":"asa.preprocessed/v1"}',
                                            encoding="utf-8")

        out = FlowFinalizer(storage, flow.flow_id).finalize("failed", reason="test failure")
        assert out["status"] == "failed" and out["changed"] is True
        assert not bundle.exists(), "failed flow must not leave a half product"
        assert (flow.dir / "failure.json").exists()
        assert out["preprocess"]["cleaned"] == [str(bundle)], out
        row = _rows(storage, flow.flow_id, "cleanup")
        assert row and row[0]["reason"] == "flow_failed", row
        again = FlowFinalizer(storage, flow.flow_id).finalize("failed", reason="again")
        assert again["changed"] is False and again["idempotent"] is True
        assert len(_rows(storage, flow.flow_id, "cleanup")) == 1
        print("failed flow cleanup ok: partial bundle removed, failure.json kept")
    return flow.flow_id


def test_preprocess_failure_start_and_cleanup_rows():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        storage = StorageManager(root / "data")
        bad = Dataset(
            units=[Unit(unit_id="bad", path=root / "missing.npz", subject="S0",
                        label="0", meta={"kind": "array", "row": 0})],
            source_format="array_npz", sfreq=200.0)
        flow = Flow(storage.root / "runs" / "flows", flow_id="FAILPREP")
        out_dir = flow.dir / "preprocess"
        try:
            preprocess_dataset(bad, PreprocessSpec(window_s=None), out_dir,
                               flow=flow, ledger=storage)
        except AsaError as exc:
            assert exc.code == "F-060", exc
        else:
            raise AssertionError("expected F-060")
        rows = [r for r in storage.ledger(flow_id=out_dir.parent.name)
                if r.get("kind") == "preprocess"]
        assert [r["action"] for r in rows] == ["start", "create", "cleanup"], rows
        assert rows[1]["status"] == "failed" and rows[1]["n_errors"] == 1, rows[1]
        assert rows[2]["reason"] == "preprocess_failed", rows[2]
        assert not out_dir.exists(), "failed preprocessing bundle must be removed"
        print("preprocess failure ledger ok: start -> create(failed) -> cleanup")
    return out_dir.parent.name


def main() -> int:
    for test in (
        test_pipeline_keeps_bundle_by_default,
        test_pipeline_cleanup_when_keep_false,
        test_failed_flow_removes_partial_bundle,
        test_preprocess_failure_start_and_cleanup_rows,
    ):
        test()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
