"""Core data/build acceptance tests (run as a script; no pytest dependency).

Covers T2: split_choice -> frozen split_plan, Coordinator S0/S1 + handoff,
manual/kfold/LOSO build entry points, BIDS participants labels, unit mapping /
array passthrough, preprocessing lifecycle/cleanup, asset naming and provenance.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.asset import load_asset  # noqa: E402
from asa.core.build import (  # noqa: E402
    BuildSpec,
    Plan,
    build_asset_from_split_plan,
    build_asset_manual,
    build_preprocessing_asset,
)
from asa.core.coordinator_input import (  # noqa: E402
    assemble_coordinator_input,
    assemble_from_supervisor_handoff,
    build_handoff,
    check_handoff_safe,
    freeze_coordinator_split,
    save_coordinator_input,
    validate_coordinator_input,
)
from asa.core.errors import AsaError  # noqa: E402
from asa.core.flow import Flow  # noqa: E402
from asa.core.hashing import sha256_canonical, sha256_file  # noqa: E402
from asa.core.naming import next_asset_dir, sanitize_asset_name  # noqa: E402
from asa.core.preprocess import (  # noqa: E402
    cleanup_preprocess,
    finalize_preprocess,
    preprocess_dataset,
)
from asa.core.proposal import approve, make_proposal, save_proposal  # noqa: E402
from asa.core.readers import Dataset, Unit, load_unit_windows, read_dataset  # noqa: E402
from asa.core.records import (  # noqa: E402
    load_records,
    manual_records,
    write_manual_read_artifacts,
    write_read_artifacts,
)
from asa.core.split import loso_folds, subject_folds  # noqa: E402
from asa.core.split_plan import (  # noqa: E402
    materialize_and_freeze,
    materialize_split_plan,
    validate_split_choice,
    verify_split_plan,
)
from asa.tools.preprocess import PreprocessSpec  # noqa: E402


def _signal(rng, label: int, n_channels=4, n_times=600, sfreq=200.0):
    t = np.arange(n_times) / sfreq
    amp = 3.0 if int(label) else 0.5
    return amp * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 1, (n_channels, n_times))


def make_npz(path: Path, subjects=("S000", "S001", "S002", "S003", "S004"), per_subject=4, seed=0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    X, y, sub = [], [], []
    for s in subjects:
        for k in range(per_subject):
            label = k % 2  # every subject has both classes
            X.append(_signal(rng, label))
            y.append(label)
            sub.append(s)
    np.savez(path, X=np.stack(X), labels=np.array(y), subjects=np.array(sub), sfreq=200.0,
             unit_ids=np.array([f"{s}_r{k}" for s in subjects for k in range(per_subject)]))


def _expect_code(fn, code: str, label: str) -> None:
    try:
        fn()
    except AsaError as exc:
        assert exc.code == code, f"{label}: expected {code}, got {exc.code}: {exc}"
        print(f"  {label}: {exc.code} ok")
        return
    raise AssertionError(f"{label}: expected AsaError {code}")


def section_records(root: Path) -> None:
    print("[records/inventory/unit mapping]")
    data = root / "all.npz"
    make_npz(data)
    ds = read_dataset(data)
    assert len(ds.units) == 20
    out = write_read_artifacts(ds, root / "read")
    inv = out["inventory"]
    assert inv["n_records"] == 20 and inv["n_subjects"] == 5, inv
    assert inv["classes"] == ["0", "1"], inv["classes"]
    assert inv["unit_kind"] == "trial", inv
    assert Path(out["records_path"]).exists()
    rows = load_records(out["records_path"])
    assert len(rows) == 20 and rows[0]["record_id"] == "S000_r0", rows[0]
    assert out["records_sha256"] == sha256_file(out["records_path"])

    # array passthrough: every row is a unit, windows untouched
    windows = load_unit_windows(ds.units[0], 200.0, 2.0, 2.0)
    assert windows.shape == (1, 4, 600), windows.shape
    # array single: whole array is one unit (Profile/Supervisor mapping)
    single = read_dataset(data, unit_mapping={"array": "single", "unit": "recording"})
    assert len(single.units) == 1 and single.units[0].unit_id == "all"
    all_windows = load_unit_windows(single.units[0], 200.0, None, None)
    assert all_windows.shape == (20, 4, 600), all_windows.shape
    # raw defaults to recording units
    assert len(write_read_artifacts(single, root / "read_single")["records"]) == 1

    _expect_code(
        lambda: read_dataset(data, unit_mapping={"array": "unsupported"}),
        "F-001", "invalid unit mapping",
    )


def section_split_plan(root: Path) -> None:
    print("[split_plan S0/S1]")
    data = root / "all.npz"
    make_npz(data)
    ds = read_dataset(data)
    read = write_read_artifacts(ds, root / "read")
    records = load_records(read["records_path"])
    assert validate_split_choice({"mode": "kfold", "k": 5, "seed": 0}, records)["evaluation_kind"] == "cross_validation"

    frozen = materialize_and_freeze(records, {"mode": "kfold", "k": 5, "seed": 0},
                                    root / "split_kfold", records_sha256=read["records_sha256"])
    plan = frozen["plan"]
    assert plan["schema"] == "asa.split_plan/v1" and plan["mode"] == "kfold"
    assert plan["evaluation_kind"] == "cross_validation" and plan["n_folds"] == 5
    assert plan["n_records"] == 20 and plan["n_subjects"] == 5
    assert plan["records_sha256"] == read["records_sha256"]
    assert sum(len(f["train"]["record_ids"]) + len(f["eval"]["record_ids"]) for f in plan["folds"]) == 100
    for f in plan["folds"]:
        assert not set(f["train"]["record_ids"]) & set(f["eval"]["record_ids"])
        assert not set(f["train"]["subjects"]) & set(f["eval"]["subjects"])
        assert f["train"]["n_records"] + f["eval"]["n_records"] == 20
    assert verify_split_plan(root / "split_kfold" / "split_plan.json")["sha256"] == plan["sha256"]
    assert (root / "split_kfold" / "split_plan.sha256").read_text().strip() == plan["sha256"]
    # tamper detection
    tampered = root / "split_kfold" / "split_plan.json"
    obj = json.loads(tampered.read_text())
    obj["folds"][0]["eval"]["record_ids"] = obj["folds"][0]["eval"]["record_ids"][:1]
    tampered.write_text(json.dumps(obj))
    _expect_code(lambda: verify_split_plan(tampered), "F-002", "tampered split plan")

    loso = materialize_split_plan(records, {"mode": "loso"})
    assert loso["n_folds"] == 5 and all(f["eval"]["n_subjects"] == 1 for f in loso["folds"])

    holdout = materialize_split_plan(records, {"mode": "holdout", "val_ratio": 0.2, "seed": 0})
    assert holdout["n_folds"] == 1 and holdout["evaluation_kind"] == "holdout"
    assert 1 <= holdout["folds"][0]["eval"]["n_subjects"] < 5

    # manual two-path records
    train = Dataset(ds.units[:8], ds.source_format, ds.sfreq)
    val = Dataset(ds.units[8:12], ds.source_format, ds.sfreq)
    mrecords = manual_records(train, val)
    manual_plan = materialize_split_plan(mrecords, {"mode": "manual"})
    assert manual_plan["folds"][0]["train"]["n_records"] == 8
    assert manual_plan["folds"][0]["eval"]["n_records"] == 4

    _expect_code(lambda: validate_split_choice({"mode": "kfold", "k": 9}, records),
                 "F-030", "infeasible k")
    _expect_code(lambda: validate_split_choice({"mode": "auto"}, records),
                 "F-001", "auto split rejected")
    # subject overlap in manual records
    overlap = {"record_id": "X1", "subject": "S000", "label": "0", "split": "val"}
    _expect_code(lambda: validate_split_choice({"mode": "manual"}, mrecords + [overlap]),
                 "F-032", "manual subject overlap")
    # class missing in one manual side
    broken = [dict(r) for r in mrecords]
    for r in broken:
        if r["split"] == "val":
            r["label"] = "0"
    _expect_code(lambda: validate_split_choice({"mode": "manual"}, broken),
                 "F-031", "manual class mismatch")
    # dataset-level folds agree with split_plan
    assert len(subject_folds(ds, k=5, seed=0)) == 5
    assert len(loso_folds(ds)) == 5


def _prepare_flow_bundle(root: Path, flow_id: str = "flow-test") -> tuple[Path, dict, dict]:
    """Create a flow dir with proposal/approval/preprocess/read artifacts."""
    data = root / "all.npz"
    make_npz(data)
    ds = read_dataset(data)
    read = write_read_artifacts(ds, root / "flow" / flow_id / "read")
    task_card = {
        "schema_version": "asa.task_card/v2",
        "task_id": "task-1", "dataset": str(data), "task_family": "eeg-classification",
        "classes": ["0", "1"], "unit": "trial",
        "data_facts": {"n_records": 20, "n_subjects": 5},
        "grouping": {"subject_key": "subject", "disjoint": True},
        "hypotheses": [{"id": "H1", "statement": "bandpower separates classes"}],
        "protocol": {"split_mode": "kfold", "val_reuse": True},
    }
    preprocessing = {"bandpass": [0.1, 40.0], "notch": 50.0, "resample_hz": None,
                     "window_s": None, "step_s": None,
                     "unit_mapping": {"unit": "trial", "array": "passthrough"}}
    proposal = make_proposal(task_card, preprocessing)
    meta = save_proposal(proposal, root / "flow" / flow_id / "proposal")
    approval = approve(proposal, meta["artifacts"], mode="auto")
    approval_path = root / "flow" / flow_id / "approval.json"
    approval_path.write_text(json.dumps(approval), encoding="utf-8")
    spec = PreprocessSpec.from_dict(preprocessing)
    pp = preprocess_dataset(ds, spec, root / "flow" / flow_id / "preprocess")
    bundle = assemble_coordinator_input(
        flow_id=flow_id,
        task_card_path=meta["artifacts"][0]["path"],
        inventory_path=read["inventory_path"],
        records_path=read["records_path"],
        preprocess_dir=root / "flow" / flow_id / "preprocess",
        split_choice={"mode": "kfold", "k": 5, "seed": 0},
        budget={"token": 50_000, "wall_time_s": 600, "concurrency": 1},
        preprocessing_spec_path=meta["artifacts"][1]["path"],
        approval_path=approval_path,
        proposal_path=meta["proposal"],
    )
    saved = save_coordinator_input(bundle, root / "flow" / flow_id)
    return approval_path, bundle, {"read": read, "meta": meta, "path": saved["path"],
                                   "preprocess": pp, "dataset": ds}


def section_coordinator(root: Path) -> None:
    print("[coordinator input S0/S1 + handoff]")
    _, bundle, extra = _prepare_flow_bundle(root)
    checked = validate_coordinator_input(bundle)
    assert checked["ok"] and checked["split_summary"]["n_folds"] == 5
    frozen = freeze_coordinator_split(bundle, root / "flow" / "flow-test" / "split")
    assert frozen["sha256"] == verify_split_plan(frozen["path"])["sha256"]
    flow = Flow(root / "runs")
    flow.data["flow_id"] = flow.flow_id
    flow.data["phase"] = "analysis"
    flow.set_phase("split_frozen")
    from asa.core.coordinator_input import record_split_frozen

    flow.set_phase("build")
    record_split_frozen(flow, frozen)
    reloaded = Flow.load(flow.flow_path)
    assert reloaded.data["phase"] == "split_frozen"
    assert any(e.get("kind") == "split_frozen" for e in reloaded.data["events"])

    handoff = build_handoff(bundle, frozen)
    check_handoff_safe(handoff)
    assert handoff["split"]["sha256"] == frozen["sha256"]
    assert handoff["split"]["n_folds"] == 5
    assert "record_ids" not in json.dumps(handoff)
    assert ".npz" not in json.dumps(handoff)
    assert handoff["preprocessing"]["n_errors"] == 0
    assert handoff["dataset_summary"]["n_records"] == 20
    assert handoff["budget"]["token"] == 50_000
    print("  handoff safe:", handoff["split"]["n_folds"], "folds")

    # T1 supervisor-handoff adapter -> R13 bundle
    ds = extra["dataset"]
    train = Dataset([u for u in ds.units if u.subject in ("S000", "S001")], ds.source_format, ds.sfreq)
    val = Dataset([u for u in ds.units if u.subject in ("S002", "S003")], ds.source_format, ds.sfreq)
    flow2 = Flow(root / "runs_adapter", flow_id="flow-adapter")
    handoff_t1 = {
        "schema": "asa.handoff/v1",
        "flow_id": "flow-adapter",
        "task_card": {"path": bundle["task_card"]["path"],
                      "sha256": bundle["task_card"]["sha256"],
                      "body": extra["meta"] and json.loads(Path(bundle["task_card"]["path"]).read_text())},
        "preprocessing": {
            "path": bundle["preprocessing"]["spec"]["path"],
            "sha256": bundle["preprocessing"]["spec"]["sha256"],
            "spec": json.loads(Path(bundle["preprocessing"]["spec"]["path"]).read_text()),
            "result": {"out_dir": str(Path(bundle["preprocessing"]["report"]["path"]).parent),
                       "manifest_sha256": bundle["preprocessing"]["manifest"]["sha256"],
                       "n_errors": 0},
        },
        "approval": json.loads(Path(bundle["approval"]["path"]).read_text()),
    }
    adapted = assemble_from_supervisor_handoff(
        flow=flow2, handoff=handoff_t1, train=train, val=val,
        split_choice={"mode": "manual"}, budget={"token": 10_000},
    )
    assert adapted["split_choice"]["mode"] == "manual"
    afrozen = freeze_coordinator_split(adapted, flow2.dir / "split")
    assert afrozen["plan"]["mode"] == "manual"
    assert afrozen["plan"]["folds"][0]["train"]["n_records"] == 8
    assert afrozen["plan"]["folds"][0]["eval"]["n_records"] == 8
    ahandoff = build_handoff(adapted, afrozen)
    check_handoff_safe(ahandoff)
    print("  supervisor handoff adapter ok")

    # budget invalid
    bad_budget = json.loads(json.dumps(bundle))
    bad_budget["budget"]["token"] = 0
    _expect_code(lambda: validate_coordinator_input(bad_budget), "F-001", "invalid budget")
    # no approval -> NOT_APPROVED
    no_approval = dict(bundle)
    no_approval["approval"] = None
    no_approval["proposal"] = None
    _expect_code(lambda: validate_coordinator_input(no_approval), "F-003", "missing approval")
    # hash mismatch
    bad = json.loads(json.dumps(bundle))
    bad["records"]["sha256"] = "0" * 64
    _expect_code(lambda: validate_coordinator_input(bad), "F-002", "records hash mismatch")
    # preprocessing errors
    pre_dir = Path(bundle["preprocessing"]["report"]["path"]).parent
    report = json.loads((pre_dir / "report.json").read_text())
    report["n_errors"] = 1
    (pre_dir / "report.json").write_text(json.dumps(report))
    bundle2 = assemble_coordinator_input(
        flow_id="flow-test",
        task_card_path=bundle["task_card"]["path"],
        inventory_path=bundle["inventory"]["path"],
        records_path=bundle["records"]["path"],
        preprocess_dir=pre_dir,
        split_choice={"mode": "kfold", "k": 5, "seed": 0},
        preprocessing_spec_path=bundle["preprocessing"]["spec"]["path"],
        approval_path=None,
        proposal_path=None,
    )
    _expect_code(lambda: validate_coordinator_input(bundle2, require_approval=False),
                 "F-020", "preprocessing incomplete")


def section_builds(root: Path) -> None:
    print("[build: manual/kfold/LOSO + naming + provenance + preprocessing asset]")
    train_path = root / "train.npz"
    val_path = root / "val.npz"
    make_npz(train_path, subjects=("S000", "S001", "S002", "S003"))
    make_npz(val_path, subjects=("S004", "S005", "S006"), seed=1)
    small_plan = [Plan("bp-logreg", "bandpower_meanstd", {}, "logreg", {"C": 1.0})]

    assets_root = root / "assets"
    out1 = next_asset_dir(assets_root, "user model")
    assert out1.name == "user-model", out1
    res = build_asset_manual(train_path, val_path, out1,
                             BuildSpec(name="user-model", plans=small_plan))
    assert Path(res["asset_path"]).exists() and res["validation_protocol"] == "holdout"
    asset = load_asset(out1)
    assert asset.raw["asset_class"] == "full"
    assert asset.raw["provenance"]["code_version"]
    assert asset.raw["provenance"]["build_config"]["seed"] == 0
    assert asset.raw["provenance"]["build_config"]["plans"][0]["id"] == "bp-logreg"
    assert asset.raw["hashes"]["asset_sha256"]
    # naming: second build gets -v2 and never overwrites
    out2 = next_asset_dir(assets_root, "user model")
    assert out2.name == "user-model-v2", out2
    build_asset_manual(train_path, val_path, out2, BuildSpec(name="user-model", plans=small_plan))
    assert out1.exists() and out2.exists()
    assert sanitize_asset_name("a/b:c") == "a-b-c"
    _expect_code(lambda: next_asset_dir(assets_root, ""), "F-001", "empty asset name")

    # kfold build from frozen split plan (OOF protocol)
    all_data = root / "all.npz"
    make_npz(all_data)
    ds = read_dataset(all_data)
    read = write_read_artifacts(ds, root / "read_build")
    records = load_records(read["records_path"])
    frozen = materialize_and_freeze(records, {"mode": "kfold", "k": 5, "seed": 0},
                                    root / "split_build", records_sha256=read["records_sha256"])
    spec = BuildSpec(name="kfold-demo", plans=small_plan,
                     provenance={"task_card_sha256": "t" * 64,
                                 "preprocessing_sha256": "p" * 64,
                                 "dataset_summary_sha256": "d" * 64})
    kres = build_asset_from_split_plan(ds, frozen["path"], root / "asset_kfold", spec)
    assert kres["validation_protocol"] == "oof" and kres["n_folds"] == 5
    kasset = json.loads(Path(kres["asset_path"]).read_text())
    assert kasset["validation"]["protocol"] == "oof"
    assert kasset["validation"]["evaluation_kind"] == "cross_validation"
    assert len(kasset["validation"]["fold_metrics"]) == 5
    assert kasset["provenance"]["split_sha256"] == frozen["sha256"]
    assert kasset["provenance"]["records_sha256"] == read["records_sha256"]
    assert kasset["provenance"]["task_card_sha256"] == "t" * 64
    assert kasset["provenance"]["build_config"]["plans"][0]["classifier"] == "logreg"

    # LOSO build entry
    loso_data = root / "loso.npz"
    make_npz(loso_data, subjects=("A", "B", "C", "D"), per_subject=2)
    lds = read_dataset(loso_data)
    lread = write_read_artifacts(lds, root / "read_loso")
    lrec = load_records(lread["records_path"])
    lfrozen = materialize_and_freeze(lrec, {"mode": "loso"}, root / "split_loso",
                                     records_sha256=lread["records_sha256"])
    lres = build_asset_from_split_plan(lds, lfrozen["path"], root / "asset_loso",
                                       BuildSpec(name="loso-demo", plans=small_plan))
    assert lres["validation_protocol"] == "oof" and lres["n_folds"] == 4
    lasset = json.loads(Path(lres["asset_path"]).read_text())
    assert len(lasset["validation"]["fold_metrics"]) == 4
    print("  builds ok: manual holdout, kfold OOF, loso OOF")

    # preprocessing asset class
    pp_dir = root / "pp_asset"
    pres = build_preprocessing_asset(PreprocessSpec(window_s=2.0, step_s=2.0), pp_dir,
                                     name="prep-spec", provenance={"task_card_sha256": "x"})
    assert pres["asset_class"] == "preprocessing"
    praw = json.loads(Path(pres["asset_path"]).read_text())
    assert praw["schema_version"] == "asa.asset/v1"
    assert praw["asset_class"] == "preprocessing"
    assert praw["fitted"] is None
    assert praw["preprocessing"]["spec"]["window_s"] == 2.0
    body = {k: v for k, v in praw.items() if k != "hashes"}
    assert praw["hashes"]["asset_sha256"] == sha256_canonical(body)


def section_preprocess_lifecycle(root: Path) -> None:
    print("[preprocess lifecycle: runs/<flow>/preprocess + ledger + cleanup]")
    data = root / "all.npz"
    make_npz(data)
    ds = read_dataset(data)
    flow = Flow(root / "runs")
    ledger = root / "runs" / "ledger.jsonl"
    spec = PreprocessSpec(window_s=None)
    res = preprocess_dataset(ds, spec, flow=flow, ledger=ledger)
    assert Path(res["out_dir"]) == flow.dir / "preprocess", res["out_dir"]
    assert res["status"] == "ok" and res["n_errors"] == 0
    entries = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
    assert entries[-1]["action"] == "create" and entries[-1]["kind"] == "preprocess"
    assert entries[-1]["status"] == "ok" and entries[-1]["flow_id"] == flow.flow_id
    assert Path(res["manifest"]).exists() and Path(res["out_dir"]).exists()
    # keep flag
    kept = finalize_preprocess(res, keep=True, flow=flow, ledger=ledger)
    assert kept["kept"] and Path(res["out_dir"]).exists()
    # normal finalize removes the bundle
    done = finalize_preprocess(res, keep=False, flow=flow, ledger=ledger)
    assert done["cleaned"] and not Path(res["out_dir"]).exists()
    entries = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
    assert [e["action"] for e in entries][-2:] == ["keep", "cleanup"]

    # all-units-failed preprocessing cleans up and raises F-060
    bad = Dataset(units=[Unit(unit_id="bad", path=root / "missing.npz", subject="S0",
                              label="0", meta={"kind": "array", "row": 0})],
                  source_format="array_npz", sfreq=200.0)
    fail_dir = root / "runs" / "fail" / "preprocess"
    try:
        preprocess_dataset(bad, spec, fail_dir, ledger=ledger)
        raise AssertionError("expected F-060")
    except AsaError as exc:
        assert exc.code == "F-060", exc
        print("  failed preprocessing:", exc.code)
    assert not fail_dir.exists(), "failed preprocessing must be cleaned up"
    entries = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
    assert entries[-2]["status"] == "failed" and entries[-1]["action"] == "cleanup"
    # explicit cleanup of a kept bundle
    res2 = preprocess_dataset(ds, spec, root / "kept2", ledger=ledger)
    removed = cleanup_preprocess(res2["out_dir"], ledger=ledger, reason="test")
    assert removed["cleaned"] and not Path(res2["out_dir"]).exists()


def section_bids(root: Path) -> None:
    print("[BIDS participants.tsv labels]")
    import mne

    bids = root / "bids"
    bids.mkdir(parents=True)
    (bids / "participants.tsv").write_text(
        "participant_id\tage\tgroup\n"
        "sub-001\t30\tpatient\n"
        "sub-002\t41\tcontrol\n"
        "sub-003\t29\t\n",
        encoding="utf-8",
    )
    for name in ("sub-001_task-rest_eeg.edf", "sub-002_task-rest_eeg.edf"):
        raw = mne.io.RawArray(
            np.random.default_rng(3).normal(0, 1, (4, 400)).astype("float64") * 1e-5,
            mne.create_info(["Fz", "Cz", "Pz", "Oz"], 200.0, "eeg"), verbose="ERROR")
        mne.export.export_raw(bids / name, raw, fmt="edf", overwrite=True, verbose="ERROR")
    ds = read_dataset(bids)
    assert ds.source_format == "bids" and len(ds.units) == 2
    by_subject = {u.subject: u for u in ds.units}
    assert set(by_subject) == {"001", "002"}, by_subject.keys()
    assert by_subject["001"].label == "patient"
    assert by_subject["002"].label == "control"
    print("  bids labels:", {s: u.label for s, u in by_subject.items()})
    # explicit label column / missing label stays None
    labels = read_dataset(bids, unit_mapping={"label_column": "group"})
    assert {u.subject: u.label for u in labels.units} == {"001": "patient", "002": "control"}
    try:
        from asa.core.readers import read_participants

        read_participants(bids, "no_such_column")
        raise AssertionError("expected READ error")
    except AsaError as exc:
        assert exc.code == "F-010", exc


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        section_records(root / "records_case")
        section_split_plan(root / "split_case")
        section_coordinator(root / "coord_case")
        section_builds(root / "build_case")
        section_preprocess_lifecycle(root / "prep_case")
        section_bids(root / "bids_case")
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
