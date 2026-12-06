"""Asset contract: full (raw / feature-array) vs preprocessing-only."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.apply import apply_path  # noqa: E402
from asa.core.asset_contract import validate_asset_contract  # noqa: E402
from asa.core.build import build_preprocessing_asset  # noqa: E402
from asa.core.errors import AsaError  # noqa: E402
from asa.core.hashing import sha256_canonical, sha256_file  # noqa: E402
from asa.tools.preprocess import PreprocessSpec  # noqa: E402


def _write_asset(root: Path, *, input_kind="raw_eeg", features="bandpower_meanstd",
                 with_spec=True, tamper=False, compat=True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    model = root / "model.joblib"
    model.write_bytes(b"model-bytes")
    sha = sha256_file(model)
    body = {
        "schema_version": "asa.asset/v1",
        "asset_id": "demo",
        "name": "demo",
        "version": "1.0.0",
        "asset_class": "full",
        "task": {"labels": {"0": "a", "1": "b"}, "unit": "recording"},
        "method": {"features": features, "feature_params": {}, "feature_dim": 6,
                   "classifier": "hgb", "classifier_params": {}},
        "preprocessing": {"spec": {
            "bandpass": [0.5, 45.0], "notch": 60.0, "resample_hz": 200.0,
            "window_s": 2.0, "step_s": 2.0,
            "unit_mapping": {"unit": "recording", "array": "passthrough",
                             "label_column": None},
        } if with_spec else {}},
        "fitted": {"model_file": "model.joblib", "model_sha256": sha,
                   "n_features": 6},
        "validation": {"metrics": {"balanced_accuracy": 0.8}},
        "adaptation": {"kind": "none"},
    }
    if compat:
        body["compat"] = {
            "channels": ["F3", "C3"],
            "input": input_kind,
            "raw_eeg": input_kind == "raw_eeg",
            "feature_dim": 6,
        }
    if tamper:
        model.write_bytes(b"tampered")
    body["hashes"] = {"asset_sha256": sha256_canonical(
        {k: v for k, v in body.items() if k != "hashes"})}
    (root / "asset.json").write_text(json.dumps(body), encoding="utf-8")
    return root


def test_raw_full_asset_contract():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_asset(Path(tmp) / "asset")
        res = validate_asset_contract(root)
        assert res["ok"], res
        assert res["asset_class"] == "full" and res["input"] == "raw_eeg", res
    print("raw full asset contract ok")


def test_feature_array_contract_and_inconsistency():
    with tempfile.TemporaryDirectory() as tmp:
        ok = _write_asset(Path(tmp) / "ok", input_kind="feature_array",
                          features="precomputed")
        assert validate_asset_contract(ok)["ok"]
        bad = _write_asset(Path(tmp) / "bad", input_kind="feature_array",
                           features="bandpower_meanstd")
        res = validate_asset_contract(bad)
        assert not res["ok"] and any("precomputed" in e["message"] for e in res["errors"])
    print("feature-array contract consistency ok")


def test_raw_asset_needs_preprocessing_spec():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_asset(Path(tmp) / "asset", with_spec=False)
        res = validate_asset_contract(root)
        assert not res["ok"], res
        assert any(e["field"] == "preprocessing.spec" for e in res["errors"]), res
    print("raw asset spec requirement ok")


def test_tampered_model_and_body():
    with tempfile.TemporaryDirectory() as tmp:
        root = _write_asset(Path(tmp) / "asset", tamper=True)
        res = validate_asset_contract(root)
        assert not res["ok"]
        assert any(e["field"] == "fitted.model_sha256" for e in res["errors"]), res
        raw = json.loads((root / "asset.json").read_text(encoding="utf-8"))
        raw["asset_id"] = "changed"
        (root / "asset.json").write_text(json.dumps(raw), encoding="utf-8")
        res2 = validate_asset_contract(root)
        assert any(e["field"] == "hashes.asset_sha256" for e in res2["errors"]), res2
    print("asset/model hash checks ok")


def test_preprocessing_asset_contract():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "prep"
        build_preprocessing_asset(PreprocessSpec(window_s=2.0, step_s=2.0), root,
                                  name="prep")
        res = validate_asset_contract(root)
        assert res["ok"], res
        assert res["asset_class"] == "preprocessing" and res["input"] == "raw_eeg"
    print("preprocessing asset contract ok")


def test_feature_asset_rejects_raw_edf_early():
    import mne

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        asset = _write_asset(root / "asset", input_kind="feature_array",
                            features="precomputed")
        info = mne.create_info(["F3", "C3"], 200.0, "eeg")
        raw = mne.io.RawArray(np.zeros((2, 400), dtype="float32"), info, verbose="ERROR")
        edf = root / "x.edf"
        mne.export.export_raw(edf, raw, fmt="edf", overwrite=True, verbose="ERROR")
        try:
            apply_path(asset, edf, root / "out", mode="batch")
        except AsaError as exc:
            assert exc.code == "F-272", exc
            assert exc.detail.get("input") == "feature_array", exc.detail
            return
        raise AssertionError("feature-array asset must reject raw EDF with F-272")


def main() -> int:
    test_raw_full_asset_contract()
    test_feature_array_contract_and_inconsistency()
    test_raw_asset_needs_preprocessing_spec()
    test_tampered_model_and_body()
    test_preprocessing_asset_contract()
    test_feature_asset_rejects_raw_edf_early()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
