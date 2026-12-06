"""Apply/asset acceptance tests (T4; run as a script, no pytest dependency).

Covers R52-R55/R92: EA/CORAL/self-training adaptation, reference (external)
evaluation, asset export/import (MANIFEST + sha256 + license, rename suffix),
preprocessing-only backend (native formats only, manifest/report, batch/single/
segment), and builds from preprocessed bundles.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True

from asa.core.adaptation import adapt_features  # noqa: E402
from asa.core.apply import apply_path  # noqa: E402
from asa.core.asset import load_asset  # noqa: E402
from asa.core.assetpack import (  # noqa: E402
    EXPORT_SCHEMA,
    export_asset,
    import_asset,
)
from asa.core.build import BuildSpec, build_asset, build_preprocessing_asset  # noqa: E402
from asa.core.errors import AsaError  # noqa: E402
from asa.core.only_preprocess import (  # noqa: E402
    apply_preprocessing_only,
    inspect_windows,
)
from asa.core.preprocess import preprocess_dataset  # noqa: E402
from asa.core.preprocessed_input import (  # noqa: E402
    build_from_preprocessed,
    read_label_table,
    validate_preprocessed_bundle,
)
from asa.core.readers import Dataset, read_dataset  # noqa: E402
from asa.core.storage import StorageManager  # noqa: E402
from asa.tools.preprocess import PreprocessSpec  # noqa: E402


def _signal(rng, label, n_channels=4, n_times=600, sfreq=200.0):
    t = np.arange(n_times) / sfreq
    amp = 3.0 if int(label) else 0.5
    return amp * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 1, (n_channels, n_times))


def make_npz(path: Path, subjects=("S000", "S001", "S002", "S003", "S004", "S005"),
             per_subject=4, seed=0) -> None:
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


def subset(dataset: Dataset, subjects) -> Dataset:
    return Dataset(
        units=[u for u in dataset.units if u.subject in subjects],
        source_format=dataset.source_format, sfreq=dataset.sfreq,
        channels=dataset.channels, classes=dataset.classes,
        label_map=dataset.label_map, unit_mapping=dataset.unit_mapping,
    )


def write_edf(path: Path, seed: int = 1, n_times: int = 1200) -> Path:
    import mne

    rng = np.random.default_rng(seed)
    raw = mne.io.RawArray(rng.normal(0, 1, (4, n_times)).astype("float64") * 1e-4,
                          mne.create_info(["Fz", "Cz", "Pz", "Oz"], 200.0, "eeg"),
                          verbose="ERROR")
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose="ERROR")
    return path


def expect_code(fn, code: str, label: str) -> AsaError:
    try:
        fn()
    except AsaError as exc:
        assert exc.code == code, f"{label}: expected {code}, got {exc.code}: {exc}"
        print(f"  {label}: {exc.code} ok")
        return exc
    raise AssertionError(f"{label}: expected AsaError {code}")


def _key_words(obj) -> set[str]:
    """Words used in report keys (``external_evaluation`` -> {external, evaluation})."""
    import re

    words: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            words |= {w for w in re.split(r"[^a-z0-9]+", str(k).lower()) if w}
            words |= _key_words(v)
    elif isinstance(obj, list):
        for item in obj:
            words |= _key_words(item)
    return words


def make_asset(root: Path, name: str, train: Dataset, val: Dataset,
               adaptation: dict | None = None) -> Path:
    spec = BuildSpec(
        name=name,
        preprocessing=PreprocessSpec(bandpass=None, notch=None, window_s=2.0, step_s=2.0),
        adaptation=adaptation or {"kind": "none"},
    )
    out = root / "assets" / name
    build_asset(train, val, out, spec)
    return out


def section_adaptation(root: Path, train: Dataset, val: Dataset, dataset: Dataset,
                       npz: Path, edf: Path) -> None:
    print("[adaptation: EA / CORAL / self-training]")
    labels = {u.unit_id: str(u.label) for u in dataset.units}

    # plain feature-level EA on a synthetic batch
    rng = np.random.default_rng(7)
    F = rng.normal(0, 1, (30, 3)) + np.repeat(np.arange(3)[:, None] * 4, 10, axis=0)
    subjects = np.repeat(["a", "b", "c"], 10)
    F_ea, info = adapt_features(F, subjects, {"kind": "ea"})
    assert F_ea.shape == F.shape and info["label_free"] is True
    assert info["requires_batch"] is True and "unlabelled" in info["note"]
    assert np.allclose(np.cov(F_ea[subjects == "a"].T), np.eye(3), atol=0.2)
    print("  ea whitens each subject block: cov ~ I")

    model_sha = {}
    for kind in ("per_subject_center", "per_subject_z", "ea", "coral", "self_training"):
        params = {"iterations": 2, "confidence": 0.6} if kind == "self_training" else {}
        asset_dir = make_asset(root, f"asset-{kind}", train, val,
                               {"kind": kind, "min_units": 2, "params": params})
        asset = load_asset(asset_dir)
        assert asset.adaptation["kind"] == kind
        assert asset.requires_batch is True
        assert asset.apply_modes == ["batch"]
        if kind in ("coral", "self_training"):
            ref = asset.adaptation.get("reference")
            assert ref and (asset_dir / ref["file"]).exists(), ref
        model_sha[kind] = asset.model_sha256
        rep = apply_path(asset_dir, npz, root / f"apply-{kind}", labels=labels)
        assert rep["adaptation"]["kind"] == kind
        assert rep["adaptation"]["applied"] is True
        assert rep["adaptation"]["label_free"] is True
        assert rep["n_units"] == len(dataset.units)
        assert len(rep["units"]) == len(dataset.units), rep.get("units")
        assert {"unit_id", "predicted", "predicted_code", "confidence"} <= set(rep["units"][0])
        assert rep["external_evaluation"]["enabled"] is True
        assert rep["external_evaluation"]["role"] == "reference"
        print(f"  {kind}: applied, reference metrics BA="
              f"{rep['external_evaluation']['metrics']['balanced_accuracy']:.3f}")
        # batch-only modes rejected (R94)
        expect_code(lambda a=asset_dir: apply_path(a, edf, root / f"bad-{kind}", mode="single"),
                    "F-271", f"{kind} single-mode guard")
        # self-training must not rewrite the asset model
        assert load_asset(asset_dir).model_sha256 == model_sha[kind]

    # a CORAL asset with a damaged/missing reference is invalid
    broken = root / "assets" / "broken-coral"
    shutil.copytree(root / "assets" / "asset-coral", broken)
    raw = json.loads((broken / "asset.json").read_text(encoding="utf-8"))
    raw["adaptation"].pop("reference")
    (broken / "asset.json").write_text(json.dumps(raw), encoding="utf-8")
    expect_code(lambda: apply_path(broken, npz, root / "bad-coral"), "F-273",
                "coral without reference")

    # unknown kind is rejected at build time
    expect_code(lambda: make_asset(root, "asset-bogus", train, val, {"kind": "bogus"}),
                "F-001", "unknown adaptation kind")


def section_reference_evaluation(root: Path, asset_dir: Path, dataset: Dataset,
                                 npz: Path) -> None:
    print("[apply-time reference evaluation]")
    units = [u.unit_id for u in dataset.units]
    labels = {u.unit_id: str(u.label) for u in dataset.units}
    # CSV with one unmatched row and one unknown class
    table = root / "labels.csv"
    with table.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["unit_id", "label"])
        for uid in units[2:]:
            w.writerow([uid, labels[uid]])
        w.writerow([units[1], "unknown-class"])  # known unit, unknown class
        w.writerow(["nope", "0"])                # label for a non-existent unit
    rep = apply_path(asset_dir, npz, root / "apply-eval", labels_path=table)
    ext = rep["external_evaluation"]
    assert ext["enabled"] and ext["role"] == "reference"
    assert ext["n_labelled_units"] == len(units)
    assert ext["n_matched"] == len(units) - 2
    # one unit has no label and one label names no unit -> both unmatched
    assert ext["n_unmatched"] == 2 and ext["n_unknown_class"] == 1
    assert "balanced_accuracy" in ext["metrics"] and ext["metrics"]["ci_method"]
    # One-class reference labels produce NaN AUC/kappa; the report must stay
    # standard JSON (non-finite -> null) or the pywebview bridge never settles.
    one_class = {u.unit_id: "0" for u in dataset.units}
    rep_one = apply_path(asset_dir, npz, root / "apply-one-class", labels=one_class)
    json.dumps(rep_one, allow_nan=False)
    metrics_one = rep_one["external_evaluation"]["metrics"]
    assert metrics_one.get("auc") is None, metrics_one
    print("  one-class reference metrics sanitized to null")
    # Progress callbacks report one completed unit at a time.
    progress = []
    apply_path(asset_dir, npz, root / "apply-progress",
               progress=lambda done, total, unit: progress.append((done, total)))
    assert progress[0] == (0, len(dataset.units)), progress[:3]
    assert progress[-1] == (len(dataset.units), len(dataset.units)), progress[-3:]
    # R88: the report never calls reference data val/dev/test
    forbidden = {"val", "dev", "test", "validation", "testing", "development"}
    words = _key_words(rep)
    assert not (words & forbidden), words & forbidden
    assert (root / "apply-eval" / "unit_predictions.csv").exists()
    head = (root / "apply-eval" / "unit_predictions.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "reference_label" in head, head
    print(f"  matched={ext['n_matched']} unmatched={ext['n_unmatched']} "
          f"unknown={ext['n_unknown_class']} (no val/dev/test keys)")
    # no labels -> disabled block, not an error
    rep = apply_path(asset_dir, npz, root / "apply-nolabel")
    assert rep["external_evaluation"] == {"enabled": False,
                                          "reason": "no reference labels supplied"}
    print("  labels optional: external_evaluation.enabled=False")


def section_apply_failures(root: Path, asset_dir: Path, edf: Path) -> None:
    print("[apply: per-file failures]")
    good_dir = root / "apply-mixed"
    good_dir.mkdir()
    shutil.copy(edf, good_dir / "good.edf")
    (good_dir / "broken.edf").write_bytes(b"not an edf")
    rep = apply_path(asset_dir, good_dir, root / "apply-partial")
    assert rep["status"] == "partial" and rep["n_ok"] == 1 and rep["n_errors"] == 1
    assert rep["errors"][0]["unit_id"] == "broken"
    assert (root / "apply-partial" / "predictions.csv").exists()
    assert rep["n_units_requested"] == 2 and rep["n_units"] == 1
    print("  partial batch: skipped + reported, predictions kept")

    bad_dir = root / "apply-allbad"
    bad_dir.mkdir()
    (bad_dir / "bad.edf").write_bytes(b"not an edf")
    err = expect_code(lambda: apply_path(asset_dir, bad_dir, root / "apply-failed"),
                      "F-270", "all units failed")
    report_path = Path(err.detail["report"])
    assert report_path.exists()
    failed = json.loads(report_path.read_text(encoding="utf-8"))
    assert failed["status"] == "failed" and failed["n_ok"] == 0 and failed["errors"]
    print("  all-failed job kept its report")


def section_export_import(root: Path, asset_dir: Path, data_root: Path) -> None:
    print("[asset export/import]")
    storage = StorageManager(data_root)
    zipped = export_asset(asset_dir, root / "exports" / "demo.zip",
                          license="CC-BY-4.0", storage=storage)
    manifest = zipped["manifest"]
    assert manifest["schema"] == EXPORT_SCHEMA and manifest["kind"] == "asset"
    assert manifest["license"] == "CC-BY-4.0"
    assert manifest["files"] and zipped["n_files"] == len(manifest["files"])
    for entry in manifest["files"]:
        assert entry["sha256"] and entry["size"] >= 0, entry
    assert zipped["content_sha256"] == manifest["content_sha256"]
    print(f"  export zip: {zipped['n_files']} files + MANIFEST + sha256")

    # directory export keeps the same manifest
    dir_export = export_asset(asset_dir, root / "exports" / "demo-dir", archive=False,
                              license="MIT")
    assert (Path(dir_export["path"]) / "MANIFEST.json").exists()
    expect_code(lambda: export_asset(asset_dir, dir_export["path"], archive=False),
                "F-001", "export never overwrites")

    # import; same name twice -> -v2 (never overwrites)
    first = import_asset(zipped["path"], root / "assets2", storage=storage)
    assert first["license"] == "CC-BY-4.0"
    assert first["imported_from"]["source"].endswith("demo.zip")
    assert first["imported_from"]["original_asset_sha256"]
    second = import_asset(zipped["path"], root / "assets2", storage=storage)
    assert second["renamed"] is True and Path(second["dir"]).name.endswith("-v2")
    assert Path(first["dir"]).exists() and Path(second["dir"]).exists()
    print(f"  import + rename: {Path(first['dir']).name} -> {Path(second['dir']).name}")

    # an already-imported asset re-exports/re-imports cleanly
    again = export_asset(first["dir"], root / "exports" / "again.zip")
    third = import_asset(again["path"], root / "assets3")
    assert third["imported_from"]["source"].endswith("again.zip")
    print("  re-export/re-import of imported asset ok")

    # license can be supplied on import
    lic = import_asset(zipped["path"], root / "assets2", name="licensed", license="Apache-2.0")
    assert lic["license"] == "Apache-2.0"
    assert json.loads((Path(lic["dir"]) / "asset.json").read_text())["license"] == "Apache-2.0"

    # tampered payload -> F-002; missing/invalid MANIFEST -> F-070
    tampered = root / "exports" / "tampered.zip"
    shutil.copy(zipped["path"], tampered)
    import zipfile

    with zipfile.ZipFile(tampered) as zf:
        names = zf.namelist()
        payload = {n: zf.read(n) for n in names}
    payload["asset.json"] = payload["asset.json"].replace(b'"asset_id"', b'"asset_ix"')
    with zipfile.ZipFile(tampered, "w") as zf:
        for n, data in payload.items():
            zf.writestr(n, data)
    expect_code(lambda: import_asset(tampered, root / "assets4"), "F-002", "tampered asset")

    no_manifest = root / "exports" / "nomanifest.zip"
    with zipfile.ZipFile(no_manifest, "w") as zf:
        zf.writestr("README.txt", "no asset here")
    expect_code(lambda: import_asset(no_manifest, root / "assets4"), "F-070",
                "missing MANIFEST")

    # A *bare* asset (asset.json + model, no MANIFEST) is accepted only when
    # asset.json is valid; an empty one is an invalid asset, not a missing pack.
    bad_bare = root / "exports" / "bad-bare.zip"
    with zipfile.ZipFile(bad_bare, "w") as zf:
        zf.writestr("asset.json", "{}")
    expect_code(lambda: import_asset(bad_bare, root / "assets4"), "F-273",
                "invalid bare asset")

    # ledger records export + import without touching user source files
    rows = storage.ledger()
    actions = {r.get("action") for r in rows}
    assert {"export", "import"} <= actions, actions
    assert (asset_dir / "asset.json").exists()
    print("  ledger has export/import rows; source asset untouched")


def section_only_preprocess(root: Path, asset_dir: Path, prep_asset: Path,
                            data_root: Path, edf: Path) -> None:
    print("[preprocessing-only backend]")
    storage = StorageManager(data_root)
    edf_dir = root / "edfdir"
    edf_dir.mkdir()
    write_edf(edf_dir / "s1.edf", seed=2)
    write_edf(edf_dir / "s2.edf", seed=3)
    (edf_dir / "s3.edf").write_bytes(b"this is not an edf")

    # full asset may be used for preprocessing only (R52.1)
    res = apply_preprocessing_only(
        asset_dir, edf_dir, data_root / "runs" / "prep", export_dir=root / "exported" / "prep",
        storage=storage,
    )
    assert res["status"] == "partial", res
    assert res["n_ok"] == 2 and res["n_errors"] == 1
    assert res["n_windows"] == 6 and res["dims"] == [4, 400], (res["n_windows"], res["dims"])
    assert res["errors"][0]["unit_id"] == "s3"
    assert Path(res["export"]["path"]).exists()
    assert res["export"]["n_files"] >= 3
    bundle = validate_preprocessed_bundle(res["out_dir"])
    assert bundle["n_units"] == 2 and bundle["sfreq"] == 200.0
    report = json.loads((Path(res["out_dir"]) / "report.json").read_text(encoding="utf-8"))
    assert report["schema"] == "asa.preprocessed/v1" and report["mode"] == "batch"
    assert report["source_asset"]["id"] and report["status"] == "partial"
    assert report["channels"] is None or isinstance(report["channels"], list)
    print(f"  partial batch: ok={res['n_ok']} errors={res['n_errors']} + exported copy")

    # single / segment modes
    single = apply_preprocessing_only(asset_dir, edf_dir / "s1.edf",
                                      data_root / "runs" / "single", mode="single")
    assert single["n_ok"] == 1 and single["mode"] == "single"
    seg = apply_preprocessing_only(asset_dir, edf_dir / "s1.edf", data_root / "runs" / "seg",
                                   mode="segment", unit_id="s1", window_index=1)
    assert seg["report"]["n_windows"] == 1 and seg["report"]["mode"] == "segment"
    assert inspect_windows(asset_dir, edf_dir / "s1.edf")["units"][0]["n_windows"] == 3
    print("  single/segment modes ok")

    # preprocessing-class asset works the same way (no model in the asset)
    prep = apply_preprocessing_only(prep_asset, edf_dir / "s1.edf", data_root / "runs" / "prepasset")
    assert prep["n_ok"] == 1 and prep["report"]["source_asset"]["asset_class"] == "preprocessing"
    print("  preprocessing-class asset ok")

    # arrays are not native -> F-011 (R53.1)
    err = expect_code(lambda: apply_preprocessing_only(asset_dir, root / "all.npz",
                                                       data_root / "runs" / "arraybad"),
                      "F-011", "array input rejected")
    assert err.detail.get("reason") == "UNSUPPORTED_FORMAT"

    # every unit failing still writes the report, then raises F-060 (R52.3)
    fail_dir = root / "faildir"
    fail_dir.mkdir()
    (fail_dir / "bad.edf").write_bytes(b"not an edf")
    err = expect_code(lambda: apply_preprocessing_only(asset_dir, fail_dir,
                                                       data_root / "runs" / "allbad"),
                      "F-060", "all units failed")
    report_path = Path(err.detail["report"])
    assert report_path.exists()
    failed = json.loads(report_path.read_text(encoding="utf-8"))
    assert failed["status"] == "failed" and failed["n_ok"] == 0 and failed["errors"]
    print("  all-failed kept its report")

    # ledger entries for preprocessing-only create/export
    kinds = {(r.get("kind"), r.get("action")) for r in storage.ledger()}
    assert ("preprocess_only", "create") in kinds and ("preprocess_only", "export") in kinds
    print("  ledger records preprocess_only create/export")


def section_preprocessed_build(root: Path, dataset: Dataset, data_root: Path) -> None:
    print("[build from preprocessed products]")
    spec = PreprocessSpec(bandpass=None, notch=None, window_s=2.0, step_s=2.0)
    bundle_dir = data_root / "runs" / "bundle"
    prep = preprocess_dataset(dataset, spec, out_dir=bundle_dir)
    assert prep["n_ok"] == len(dataset.units)

    # strip manifest labels to force the user label table (R55.4/R53.3)
    manifest = bundle_dir / "manifest.csv"
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    for row in rows:
        row["label"] = ""
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["unit_id", "npz", "subject", "label", "n_windows"])
        w.writeheader()
        w.writerows(rows)

    labels_csv = root / "labels.csv"
    with labels_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["unit_id", "label"])
        for u in dataset.units:
            w.writerow([u.unit_id, u.label])
    table = read_label_table(labels_csv)
    assert table["n_rows"] == len(dataset.units)

    # missing labels are prompted, never guessed (R55.3)
    err = expect_code(lambda: build_from_preprocessed(bundle_dir, None,
                                                      root / "assets" / "nolabels"),
                      "F-210", "missing labels")
    assert err.detail["reason"] == "PREPROCESSED_LABELS_MISSING"

    # missing three-piece -> F-070 PREPROCESSED_INPUT_INVALID
    broken = root / "broken-bundle"
    shutil.copytree(bundle_dir, broken)
    (broken / "manifest.csv").unlink()
    err = expect_code(lambda: validate_preprocessed_bundle(broken), "F-070",
                      "bundle without manifest")
    assert err.detail["reason"] == "PREPROCESSED_INPUT_INVALID"

    dims_broken = root / "dims-bundle"
    shutil.copytree(bundle_dir, dims_broken)
    report = json.loads((dims_broken / "report.json").read_text(encoding="utf-8"))
    report["dims"] = [99, 99]
    (dims_broken / "report.json").write_text(json.dumps(report), encoding="utf-8")
    expect_code(lambda: validate_preprocessed_bundle(dims_broken), "F-070",
                "dims mismatch")

    # mixing raw signals and preprocessed products is rejected (R55.5)
    err = expect_code(lambda: build_from_preprocessed(bundle_dir, root / "all.npz",
                                                      root / "assets" / "mixed",
                                                      labels_path=labels_csv),
                      "F-070", "mixed input types")
    assert err.detail.get("mixed_input") is True

    # the real build: holdout split frozen inside the preprocessed bundle
    out = root / "assets" / "from-preprocessed"
    res = build_from_preprocessed(bundle_dir, None, out, labels_path=labels_csv,
                                  split_choice={"mode": "holdout", "seed": 0, "val_ratio": 0.25})
    assert Path(res["asset_path"]).exists()
    assert res["validation_protocol"] == "holdout"
    assert res["input"]["train"]["manifest_sha256"]
    assert res["provenance"]["input_type"] == "preprocessed"
    asset = load_asset(out)
    assert asset.raw["compat"]["input"] == "preprocessed", asset.raw["compat"]
    assert asset.raw["compat"]["raw_eeg"] is False
    assert asset.raw["preprocessing"]["spec"]["bandpass"] is None
    prov = asset.raw["provenance"]
    assert prov["preprocessing_manifest_sha256"] and prov["preprocessing_spec_sha256"]
    # the asset predicts on the same bundle
    rep = apply_path(out, bundle_dir, root / "apply-from-preprocessed")
    assert rep["n_units"] == len(dataset.units)
    print("  holdout build from bundle: provenance manifest/spec hashes recorded")
    return bundle_dir, labels_csv


def section_cli(root: Path, asset_dir: Path, data_root: Path, npz: Path, edf: Path,
                bundle_dir: Path, labels_csv: Path) -> None:
    print("[CLI: apply --labels / export-asset / import-asset / apply-preprocess / build]")
    from asa import cli
    old_key = os.environ.get("ASA_STUDIO_API_KEY")
    os.environ["ASA_STUDIO_API_KEY"] = "test-cli-key"

    labels_csv = root / "cli-labels.csv"
    ds = read_dataset(npz)
    with labels_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["unit_id", "label"])
        for u in ds.units:
            w.writerow([u.unit_id, u.label])
    assert cli.main(["apply", "--asset", str(asset_dir), "--input", str(npz),
                     "--out", str(root / "cli-apply"), "--labels", str(labels_csv)]) == 0
    assert cli.main(["export-asset", "--asset", str(asset_dir),
                     "--dest", str(root / "cli-exports" / "a.zip"),
                     "--license", "CC0-1.0"]) == 0
    assert cli.main(["import-asset", "--src", str(root / "cli-exports" / "a.zip"),
                     "--assets-root", str(root / "cli-assets")]) == 0
    assert cli.main(["apply-preprocess", "--asset", str(asset_dir), "--input", str(edf),
                     "--out", str(data_root / "runs" / "cli-prep")]) == 0
    assert cli.main(["preprocess-check", "--path", str(data_root / "runs" / "prep")]) == 0
    assert cli.main(["inspect-windows", "--asset", str(asset_dir), "--input", str(edf)]) == 0
    # preprocessed build route (+ mixed inputs rejected)
    assert cli.main(["build", "--train", str(bundle_dir), "--name", "cli-pre",
                     "--out", str(root / "assets" / "cli-pre"),
                     "--labels", str(labels_csv), "--split-mode", "holdout"]) == 0
    assert cli.main(["build", "--train", str(bundle_dir), "--val", str(npz),
                     "--name", "cli-mixed", "--out", str(root / "assets" / "cli-mixed"),
                     "--labels", str(labels_csv)]) == 1
    if old_key is None:
        os.environ.pop("ASA_STUDIO_API_KEY", None)
    else:
        os.environ["ASA_STUDIO_API_KEY"] = old_key
    print("  CLI dispatch ok (build from preprocessed; mixed inputs rejected; API key env)")


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_root = root / "data"
        data_root.mkdir()
        npz = root / "all.npz"
        make_npz(npz)
        dataset = read_dataset(npz)
        train = subset(dataset, ("S000", "S001", "S002"))
        val = subset(dataset, ("S003", "S004", "S005"))
        asset_dir = make_asset(root, "asset-plain", train, val)
        edf = write_edf(root / "sample.edf")
        prep_asset_dir = root / "assets" / "prep-only"
        build_preprocessing_asset(PreprocessSpec(bandpass=None, notch=None,
                                                window_s=2.0, step_s=2.0),
                                  prep_asset_dir, name="prep-only")

        section_adaptation(root, train, val, dataset, npz, edf)
        section_reference_evaluation(root, asset_dir, dataset, npz)
        section_apply_failures(root, asset_dir, edf)
        section_export_import(root, asset_dir, data_root)
        section_only_preprocess(root, asset_dir, prep_asset_dir, data_root, edf)
        bundle_dir, labels_csv = section_preprocessed_build(root, dataset, data_root)
        section_cli(root, asset_dir, data_root, npz, edf, bundle_dir, labels_csv)
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
