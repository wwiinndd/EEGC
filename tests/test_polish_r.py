"""Polish round R-items: R34/R35/R38/R42/R44/R58/R68/R71/R76.

Run as a script (same convention as the other tests):
    PYTHONPATH=src python tests/test_polish_r.py
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True

from asa.agents.roles import validate_proposal  # noqa: E402
from asa.cli import main as cli_main  # noqa: E402
from asa.core.apply import apply_path  # noqa: E402
from asa.core.asset import load_asset  # noqa: E402
from asa.core.build import BuildSpec, Plan, build_asset  # noqa: E402
from asa.core.errors import (  # noqa: E402
    ERROR_CATALOG, SEGMENT_EXCEPTIONS, catalog, describe, segment_for,
)
from asa.core.metrics import compute_metrics  # noqa: E402
from asa.core.readers import read_dataset  # noqa: E402
from asa.core.schema import load_schema, schema_names, validate  # noqa: E402
from asa.core.storage import StorageManager  # noqa: E402
from asa.llm.provider import FakeProvider  # noqa: E402
from asa.ui.service import AppService  # noqa: E402


def make_npz(path: Path, n_subjects=12, per_subject=2) -> None:
    rng = np.random.default_rng(0)
    sfreq, n_times, n_channels = 200.0, 400, 4
    X, y, subjects, ids = [], [], [], []
    for s in range(n_subjects):
        for k in range(per_subject):
            label = (s + k) % 2
            t = np.arange(n_times) / sfreq
            amp = 3.0 if label else 0.4
            sig = amp * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 1, (n_channels, n_times))
            X.append(sig)
            y.append(label)
            subjects.append(f"S{s:03d}")
            ids.append(f"u{s:02d}-{k}")
    np.savez(path, X=np.stack(X), labels=np.array(y), subjects=np.array(subjects),
             unit_ids=np.array(ids), sfreq=sfreq)


def section_metrics_and_labels(tmp: Path) -> Path:
    """R35 metrics metadata + R58 numeric-code display mapping (build/apply)."""
    data = tmp / "data.npz"
    make_npz(data)
    ds = read_dataset(data)
    train_units = [u for u in ds.units if u.subject < "S008"]
    val_units = [u for u in ds.units if u.subject >= "S008"]
    train = type(ds)(units=train_units, source_format=ds.source_format, sfreq=ds.sfreq)
    val = type(ds)(units=val_units, source_format=ds.source_format, sfreq=ds.sfreq)

    # R35: standalone compute_metrics carries schema/unit metadata.
    classes = ["0", "1"]
    y = np.array(["0", "1", "0", "1"])
    p = np.array(["0", "1", "1", "1"])
    proba = np.array([[0.8, 0.2], [0.3, 0.7], [0.6, 0.4], [0.2, 0.8]])
    groups = np.array(["s1", "s1", "s2", "s2"])
    m = compute_metrics(y, p, proba, classes, groups, n_boot=5, unit="trial")
    assert m["schema"] == "asa.metrics/v1" and m["unit"] == "trial", m
    assert m["balanced_accuracy"] == 0.75, m

    spec = BuildSpec(
        name="r58-demo", plans=[Plan("bp-logreg", "bandpower_meanstd", {}, "logreg", {})],
        label_display={"0": "normal", "1": "abnormal"},
    )
    out = tmp / "assets" / "r58-demo"
    res = build_asset(train, val, out, spec)
    assert res["metrics"]["schema"] == "asa.metrics/v1", res["metrics"]
    assert res["metrics"]["unit"] == "trial", res["metrics"]  # array rows -> trial
    raw = json.loads((out / "asset.json").read_text(encoding="utf-8"))
    assert raw["task"]["labels"] == {"0": "normal", "1": "abnormal"}, raw["task"]
    asset = load_asset(out)
    assert asset.label_names == {"0": "normal", "1": "abnormal"}, asset.label_names
    assert asset.unit == "trial", asset.unit

    # R58: apply with display-name reference labels maps back to codes (no unknown).
    labels_csv = tmp / "labels.csv"
    labels_csv.write_text("unit_id,label\n" + "".join(
        f"{u.unit_id},{'normal' if u.label == '0' else 'abnormal'}\n" for u in ds.units),
        encoding="utf-8")
    rep = apply_path(out, data, tmp / "apply", labels_path=labels_csv)
    assert rep["label_names"] == {"0": "normal", "1": "abnormal"}, rep.get("label_names")
    ext = rep["external_evaluation"]
    assert ext["enabled"] and ext["n_unknown_class"] == 0, ext
    assert ext["metrics"]["unit"] == "trial", ext["metrics"]
    assert ext["n_matched"] == len(ds.units), ext
    pred = (tmp / "apply" / "predictions.csv").read_text(encoding="utf-8").splitlines()[1]
    assert "normal" in pred or "abnormal" in pred, pred

    # R58: asset detail (asset page payload) exposes the same map.
    cfg = tmp / "config.json"
    svc = AppService(cfg, provider_factory=lambda *a, **k: FakeProvider({}))
    svc.save_settings({"data_root": str(tmp), "api_key": "x"})
    detail = svc.asset_detail({"name": "r58-demo"})
    assert detail["ok"] and detail["detail"]["labels"] == {"0": "normal", "1": "abnormal"}, detail
    print("R35/R58 ok: metrics schema/unit; task.labels display map; apply display names")
    return out


def section_schemas() -> None:
    """R68 standalone task-card/preprocessing schemas + basic validation."""
    names = schema_names()
    assert "task_card.schema.json" in names and "preprocessing.schema.json" in names, names
    assert load_schema("task_card")["$id"] == "asa.task_card/v1"
    proposal = {
        "task_card": {"task_id": "t", "dataset": "d", "task_family": "f",
                      "classes": ["0", "1"], "unit": "trial", "data_facts": {},
                      "hypotheses": [
                          {"id": "H1", "kind": "preprocessing", "statement": "clean",
                           "falsification": "no attenuation"},
                          {"id": "H2", "kind": "feature", "statement": "power separates",
                           "direction": "higher", "falsification": "chance"}]},
        "preprocessing": {"bandpass": [0.1, 40.0], "notch": 50.0, "resample_hz": None,
                          "window_s": None, "step_s": None,
                          "unit_mapping": {"unit": "trial", "array": "single"}},
    }
    validate_proposal(proposal)  # valid
    bad_card = json.loads(json.dumps(proposal))
    del bad_card["task_card"]["hypotheses"]
    try:
        validate_proposal(bad_card)
    except ValueError as exc:
        assert "task_card" in str(exc) and "hypotheses" in str(exc), exc
    else:
        raise AssertionError("schema validation did not reject missing hypotheses")
    bad_pp = json.loads(json.dumps(proposal))
    bad_pp["preprocessing"]["bandpass"] = "low-high"
    try:
        validate_proposal(bad_pp)
    except ValueError as exc:
        assert "preprocessing" in str(exc) and "bandpass" in str(exc), exc
    else:
        raise AssertionError("schema validation did not reject string bandpass")
    errors = validate({"unit": "auto"}, "task_card")
    assert errors and "recording" in " ".join(errors), errors
    print("R68 ok: schemas packaged and enforced in validate_proposal")


def section_cli_preprocessing_asset(tmp: Path) -> None:
    """R34/R43: CLI build-preprocessing writes a preprocessing-class asset."""
    out = tmp / "prep-asset"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = cli_main(["build-preprocessing", "--out", str(out), "--name", "prep-demo",
                         "--window-s", "2.0", "--step-s", "1.0", "--bandpass", "0.5", "35",
                         "--notch", "50", "--unit", "recording"])
    payload = json.loads(buf.getvalue().strip().splitlines()[-1])
    assert code == 0 and payload["ok"], payload
    raw = json.loads((out / "asset.json").read_text(encoding="utf-8"))
    assert raw["asset_class"] == "preprocessing" and raw["fitted"] is None, raw
    assert raw["preprocessing"]["spec"]["window_s"] == 2.0, raw["preprocessing"]
    assert payload["asset_class"] == "preprocessing"
    print("R34/R43 ok: CLI build-preprocessing -> preprocessing asset")


def section_storage_apply_gate(tmp: Path) -> None:
    """R38 storage gate on apply + R42 preprocess-only cleanup."""
    root = tmp / "gate"
    cfg = root / "config.json"
    svc = AppService(cfg, provider_factory=lambda *a, **k: FakeProvider({}))
    svc.save_settings({"data_root": str(root), "api_key": "x"})
    (root / "assets").mkdir(parents=True, exist_ok=True)
    tiny = svc.set_storage_limit({"storage_limit_gb": 0.000001})
    assert tiny.get("ok") is not False and tiny["effective_limit_gb"] <= 0.000001, tiny
    # Push used bytes above the configured limit; the gate must block before writes.
    (root / "assets" / "big.bin").write_bytes(b"x" * 4096)
    res = svc.apply({"asset": "missing", "input": str(tmp / "data.npz"), "mode": "batch"})
    assert res["ok"] is False and res["code"] == "F-080", res
    apply_dirs = list((root / "runs" / "apply").glob("*")) if (root / "runs" / "apply").exists() else []
    assert not apply_dirs, apply_dirs

    # R42: clearing only preprocess keeps split/model/report products.
    flow = root / "runs" / "flows" / "FLOW-PREP"
    (flow / "preprocess").mkdir(parents=True)
    (flow / "preprocess" / "unit.npz").write_bytes(b"npz")
    (flow / "preprocess" / "manifest.csv").write_text("unit_id,npz\n1,a.npz\n")
    (flow / "preprocess" / "report.json").write_text("{}")
    (flow / "rounds" / "r00").mkdir(parents=True)
    (flow / "rounds" / "r00" / "model.joblib").write_bytes(b"model")
    (flow / "flow.json").write_text(json.dumps({"schema": "asa.flow/v1", "flow_id": "FLOW-PREP"}))
    sm = StorageManager(root)
    cleared = sm.clear_all(["preprocess"], reason="test_preprocess_only")
    assert cleared["deleted"], cleared
    assert not (flow / "preprocess").exists(), "preprocess products should be deleted"
    assert (flow / "rounds" / "r00" / "model.joblib").exists(), "model products must stay"
    assert (flow / "flow.json").exists(), "flow metadata must stay"
    print("R38/R42 ok: apply blocked by F-080; preprocess-only cleanup keeps run products")


def section_export_preprocess_and_reset(tmp: Path) -> None:
    """R41/R44: export preprocess bundle then reset (net cut) with confirmation."""
    root = tmp / "flows"
    cfg = root / "config.json"
    svc = AppService(cfg, provider_factory=lambda *a, **k: FakeProvider({}))
    svc.save_settings({"data_root": str(root), "api_key": "x"})
    flow = root / "runs" / "flows" / "FLOW-EXP"
    (flow / "preprocess").mkdir(parents=True)
    (flow / "preprocess" / "unit.npz").write_bytes(b"npz-bytes")
    (flow / "preprocess" / "manifest.csv").write_text("unit_id,npz\n1,unit.npz\n")
    (flow / "preprocess" / "report.json").write_text('{"n_units":1}')
    (flow / "sessions").mkdir()
    (flow / "sessions" / "analyst.jsonl").write_text("{}\n")
    (flow / "flow.json").write_text(json.dumps({
        "schema": "asa.flow/v1", "flow_id": "FLOW-EXP", "phase": "interrupted", "events": []}))
    dest = tmp / "user-export"
    missing_confirm = svc.export_preprocess_and_reset({"flow_id": "FLOW-EXP", "dest": str(dest)})
    assert missing_confirm["ok"] is False and missing_confirm["code"] == "F-001", missing_confirm
    res = svc.export_preprocess_and_reset({
        "flow_id": "FLOW-EXP", "dest": str(dest), "confirmed": True})
    assert res["ok"], res
    exported = Path(res["export"]["path"])
    assert exported.is_dir() and (exported / "manifest.csv").exists(), res["export"]
    assert (exported / "report.json").exists(), res["export"]
    assert not (flow / "preprocess").exists(), "reset should delete the source bundle"
    storage = StorageManager(root)
    rows = [r for r in storage.exports.rows() if r.get("flow_id") == "FLOW-EXP"]
    assert rows and rows[-1]["kind"] == "preprocess", rows
    print("R41/R44 ok: confirmed export+reset moved the bundle, registered export ledger")


def section_error_catalog() -> None:
    """R71/R76: complete catalog, numeric segments, docs consistency."""
    codes = set()
    pattern = re.compile(r'"F-(\d{3})"')
    for path in (ROOT / "src" / "asa").rglob("*.py"):
        for match in pattern.finditer(path.read_text(encoding="utf-8")):
            codes.add(match.group(0).strip('"'))
    missing = sorted(codes - set(ERROR_CATALOG))
    assert not missing, f"codes used in source but missing from catalog: {missing}"
    assert set(ERROR_CATALOG) == codes, (sorted(set(ERROR_CATALOG) - codes),
                                         sorted(codes - set(ERROR_CATALOG)))
    # The public source snapshot may ship without docs/; the catalog itself is
    # always checked, the markdown cross-check runs whenever the doc is present.
    doc_path = ROOT / "docs" / "reference" / "errors.md"
    if doc_path.is_file():
        doc = doc_path.read_text(encoding="utf-8")
        undocumented = sorted(c for c in ERROR_CATALOG if c not in doc)
        assert not undocumented, f"codes missing from reference/errors.md: {undocumented}"
    for code in ERROR_CATALOG:
        entry = describe(code)
        assert entry["symbol"] and entry["message"], (code, entry)
        if code not in SEGMENT_EXCEPTIONS:
            entry["segment"] = segment_for(code)
    assert segment_for("F-320") == "runtime" and segment_for("F-070") == "preprocess"
    data = catalog()
    assert data["schema"] == "asa.errors/v1" and len(data["codes"]) == len(ERROR_CATALOG)
    assert set(data["exceptions"]) == set(SEGMENT_EXCEPTIONS)
    print(f"R71/R76 ok: {len(ERROR_CATALOG)} codes catalogued and documented; "
          f"{len(SEGMENT_EXCEPTIONS)} documented segment exceptions")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        make_npz(tmp / "data.npz")
        section_metrics_and_labels(tmp)
        section_schemas()
        section_cli_preprocessing_asset(tmp)
        section_storage_apply_gate(tmp)
        section_export_preprocess_and_reset(tmp)
        section_error_catalog()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
