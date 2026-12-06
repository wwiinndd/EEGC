"""Asset-local feature tools, preprocessing derive, and batch feature scope."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import joblib
import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.apply import apply_path  # noqa: E402
from asa.core.asset import load_asset  # noqa: E402
from asa.core.errors import AsaError  # noqa: E402
from asa.core.hashing import sha256_canonical, sha256_file  # noqa: E402
from asa.core.readers import read_dataset  # noqa: E402
from asa.core.unit_windows import load_windows_for_unit  # noqa: E402
from asa.tools.preprocess import PreprocessSpec  # noqa: E402

TOOL_CODE = '''
import numpy as np

def feat(X, sfreq, **_):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError("expects X (n, channels, n_times)")
    return np.stack([X.mean(axis=2).mean(axis=1),
                     X.std(axis=2).mean(axis=1)], axis=1)
'''


def _write_edf(path: Path, channels, sfreq=200.0, seconds=4.0, seed=0):
    info = mne.create_info(list(channels), sfreq, "eeg")
    rng = np.random.default_rng(seed)
    data = rng.normal(scale=1e-4, size=(len(channels), int(sfreq * seconds)))
    mne.export.export_raw(path, mne.io.RawArray(data, info, verbose="ERROR"),
                          fmt="edf", overwrite=True, verbose="ERROR")
    return path


def _write_asset(root: Path, *, scope="unit", derive=None, tamper=False):
    root.mkdir(parents=True, exist_ok=True)
    tool = root / "tools" / "mytool" / "tool.py"
    tool.parent.mkdir(parents=True)
    code = TOOL_CODE
    if scope == "batch":
        code += '''
def feat_batch_guard(X, sfreq, **_):
    if len(X) < 4:
        raise ValueError("batch feature tool needs all target windows")
    return feat(X, sfreq)
'''
    tool.write_text(code, encoding="utf-8")
    tool_sha = sha256_file(tool)

    model = root / "model.joblib"
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression().fit(np.array([[0.0, 0.0], [1.0, 0.1], [0.1, 1.0], [1.0, 1.0]]),
                                   np.array([0, 0, 1, 1]))
    joblib.dump(clf, model)
    model_sha = sha256_file(model)
    if tamper:
        tool.write_text(code + "# tampered\n", encoding="utf-8")

    callable_name = "feat" if scope != "batch" else "feat_batch_guard"
    channels = ["F3", "C3"]
    body = {
        "schema_version": "asa.asset/v1",
        "asset_id": "local-tool-demo",
        "name": "local-tool-demo",
        "version": "1.0.0",
        "asset_class": "full",
        "task": {"labels": {"0": "no", "1": "yes"}, "unit": "recording"},
        "method": {
            "features": "mytool",
            "feature_dim": 2,
            "feature_scope": scope,
            "classifier": "logreg",
            "classifier_params": {},
            "tools": [{"id": "mytool", "kind": "feature", "version": "1.0.0",
                       "sha256": tool_sha, "module": "tools/mytool/tool.py",
                       "callable": callable_name}],
        },
        "preprocessing": {"spec": {
            "bandpass": None, "notch": None, "resample_hz": None,
            "window_s": 1.0, "step_s": 1.0,
            "unit_mapping": {"unit": "recording", "array": "passthrough",
                             "label_column": None},
            "channels": ["F3", "C3", "O1"],
            "derive": derive,
        }},
        "fitted": {"model_file": "model.joblib", "model_sha256": model_sha,
                   "n_features": 2},
        "compat": {"input": "raw_eeg", "raw_eeg": True, "feature_dim": 2,
                   "sampling_rate_hz": 200.0, "window_s": 1.0, "step_s": 1.0,
                   "channels": ["F3-C3", "C3-O1"] if derive else ["F3", "C3", "O1"]},
        "adaptation": {"kind": "none"},
        "validation": {"protocol": "holdout", "metrics": {"balanced_accuracy": 0.8}},
    }
    body["hashes"] = {"asset_sha256": sha256_canonical(
        {k: v for k, v in body.items() if k != "hashes"})}
    (root / "asset.json").write_text(json.dumps(body), encoding="utf-8")
    return root


def test_asset_local_feature_tool_apply():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        asset = _write_asset(root / "asset")
        edf = _write_edf(root / "s1.edf", ["F3", "C3", "O1"])
        rep = apply_path(asset, edf, root / "out", mode="batch")
        assert rep["status"] == "ok" and rep["n_units"] == 1, rep
        assert rep["feature"]["source"].startswith("asset:"), rep["feature"]
        assert rep["n_windows"] >= 2, rep["n_windows"]
        assert not (asset / "tools" / "mytool" / "__pycache__").exists(),             "loading an asset tool must not write __pycache__ into the asset"
    print("asset-local feature tool apply ok")


def test_tampered_tool_rejected():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        asset = _write_asset(root / "asset", tamper=True)
        edf = _write_edf(root / "s1.edf", ["F3", "C3", "O1"])
        try:
            apply_path(asset, edf, root / "out", mode="batch")
        except AsaError as exc:
            assert exc.code == "F-002", exc
            assert exc.detail.get("reason") == "HASH_MISMATCH", exc.detail
            return
        raise AssertionError("tampered asset tool must be rejected")


def test_derive_channels():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        edf = _write_edf(root / "s1.edf", ["F3", "C3", "O1"], seed=3)
        ds = read_dataset(edf)
        unit = ds.units[0]
        spec = PreprocessSpec(window_s=1.0, step_s=1.0,
                              bandpass=None, notch=None,
                              channels=["F3", "C3", "O1"],
                              derive=[["F3", "C3"], ["C3", "O1"]])
        windows, _sfreq, _names = load_windows_for_unit(
            unit, spec, default_sfreq=200.0, source_format=ds.source_format,
            fallback_channels=ds.channels)
        assert windows.shape[1:] == (2, 200), windows.shape
        raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
        expected = raw.get_data(picks=["F3"])[0] - raw.get_data(picks=["C3"])[0]
        assert np.allclose(windows[0, 0], expected[:200], atol=1e-4)
    print("derive bipolar channels ok")


def test_batch_feature_scope_and_single_rejection():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        asset = _write_asset(root / "asset", scope="batch")
        _write_edf(root / "a.edf", ["F3", "C3", "O1"], seed=1)
        _write_edf(root / "b.edf", ["F3", "C3", "O1"], seed=2)
        rep = apply_path(asset, root, root / "out", mode="batch")
        assert rep["status"] == "ok" and rep["n_units"] == 2, rep
        assert rep["feature"]["scope"] == "batch", rep["feature"]
        try:
            apply_path(asset, root / "a.edf", root / "out2", mode="single")
        except AsaError as exc:
            assert exc.code == "F-271", exc
            assert exc.detail.get("feature_scope") == "batch", exc.detail
            return
        raise AssertionError("batch feature scope must reject single mode")


def main() -> int:
    test_asset_local_feature_tool_apply()
    test_tampered_tool_rejected()
    test_derive_channels()
    test_batch_feature_scope_and_single_rejection()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
