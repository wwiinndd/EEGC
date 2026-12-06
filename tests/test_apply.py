"""Smoke tests for the apply slice (synthetic data; only checks it runs)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.apply import apply_path  # noqa: E402
from asa.core.errors import AsaError  # noqa: E402
from asa.tools.features import bandpower_meanstd  # noqa: E402


def make_data(seed: int = 0, n_subjects: int = 12, per_subject: int = 3):
    rng = np.random.default_rng(seed)
    sfreq, n_times, n_channels = 200.0, 600, 4
    X, y, subjects = [], [], []
    for s in range(n_subjects):
        for k in range(per_subject):
            label = (s + k) % 2
            t = np.arange(n_times) / sfreq
            amp = 3.0 if label == 1 else 0.5
            sig = amp * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 1, (n_channels, n_times))
            X.append(sig)
            y.append(label)
            subjects.append(f"S{s:03d}")
    return np.stack(X), np.array(y), np.array(subjects), sfreq


def write_asset(root: Path, model, adaptation: dict | None = None, name: str = "asset") -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, d / "model.joblib")
    asset = {
        "schema_version": "asa.asset/v1",
        "asset_id": "test-asset",
        "version": "1.0.0",
        "asset_class": "full",
        "task": {"labels": {"0": "normal", "1": "abnormal"}, "unit": "recording"},
        "method": {"features": "bandpower_meanstd", "feature_dim": 11},
        "fitted": {"model_file": "model.joblib"},
        "compat": {"sampling_rate_hz": 200.0},
        "adaptation": adaptation or {"kind": "none"},
    }
    (d / "asset.json").write_text(json.dumps(asset), encoding="utf-8")
    return d


def main() -> int:
    X, y, subjects, sfreq = make_data()
    F = bandpower_meanstd(X, sfreq)
    model = HistGradientBoostingClassifier(max_iter=50, random_state=0).fit(F, y)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        asset_dir = write_asset(root, model)
        np.savez(root / "batch.npz", X=X, subjects=subjects, sfreq=sfreq)
        rep = apply_path(asset_dir, root / "batch.npz", root / "out")
        assert rep["n_windows"] == len(X), rep
        assert (root / "out" / "predictions.csv").exists()
        print("batch ok:", rep["n_windows"], rep["adaptation"])

        # adaptation asset
        adapt_dir = write_asset(root, model, {"kind": "per_subject_center", "requires_batch": True, "min_units": 2}, name="asset_adapt")
        rep = apply_path(adapt_dir, root / "batch.npz", root / "out2")
        assert rep["adaptation"]["applied"] is True
        print("adaptation ok:", rep["adaptation"])

        # requires batch but one unit per subject -> F-271
        np.savez(root / "single.npz", X=X[:1], subjects=subjects[:1], sfreq=sfreq)
        try:
            apply_path(adapt_dir, root / "single.npz", root / "out3")
            raise AssertionError("expected F-271")
        except AsaError as exc:
            assert exc.code == "F-271", exc.code
            print("batch-only guard ok:", exc.code)
        # native EDF through the same pipeline
        import mne

        raw = mne.io.RawArray(
            np.random.default_rng(1).normal(0, 1, (4, 600)).astype("float64") * 1e-5,
            mne.create_info(["Fz", "Cz", "Pz", "Oz"], 200.0, "eeg"),
            verbose="ERROR",
        )
        edf = root / "sample.edf"
        mne.export.export_raw(edf, raw, fmt="edf", overwrite=True, verbose="ERROR")
        rep = apply_path(asset_dir, edf, root / "out_edf", mode="batch")
        assert rep["n_units"] == 1, rep
        rep = apply_path(asset_dir, edf, root / "out_single", mode="single")
        assert rep["n_windows"] == 1, rep
        rep = apply_path(asset_dir, edf, root / "out_seg", mode="segment", window_index=0)
        assert rep["n_windows"] == 1, rep
        print("edf ok:", rep["mode"], rep["n_windows"])

        # batch-only asset rejects single mode
        try:
            apply_path(adapt_dir, edf, root / "out_bad", mode="single")
            raise AssertionError("expected F-271 for single mode")
        except AsaError as exc:
            assert exc.code == "F-271", exc.code
            print("single-mode guard ok:", exc.code)
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
