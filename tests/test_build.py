"""Smoke test: cold build + apply on synthetic arrays."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.apply import apply_path  # noqa: E402
from asa.core.build import BuildSpec, build_asset  # noqa: E402
from asa.core.readers import read_dataset  # noqa: E402


def make_npz(path: Path, n_subjects=18, per_subject=3) -> None:
    rng = np.random.default_rng(0)
    sfreq, n_times, n_channels = 200.0, 600, 4
    X, y, subjects = [], [], []
    for s in range(n_subjects):
        for k in range(per_subject):
            label = (s + k) % 2
            t = np.arange(n_times) / sfreq
            amp = 3.0 if label == 1 else 0.4
            sig = amp * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 1, (n_channels, n_times))
            X.append(sig)
            y.append(label)
            subjects.append(f"S{s:03d}")
    np.savez(path, X=np.stack(X), labels=np.array(y), subjects=np.array(subjects), sfreq=sfreq)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = root / "data.npz"
        make_npz(data)
        ds = read_dataset(data)
        train_units = [u for u in ds.units if u.subject < "S012"]
        val_units = [u for u in ds.units if u.subject >= "S012"]
        train = type(ds)(units=train_units, source_format=ds.source_format, sfreq=ds.sfreq)
        val = type(ds)(units=val_units, source_format=ds.source_format, sfreq=ds.sfreq)

        spec = BuildSpec(name="synthetic-build", plans=None)
        res = build_asset(train, val, root / "asset", spec)
        m = res["metrics"]
        print("build ok:", res["plan"], round(res["dev_cv_ba"], 3), "val BA", round(m["balanced_accuracy"], 3))
        assert 0.0 <= m["balanced_accuracy"] <= 1.0
        assert (root / "asset" / "asset.json").exists()
        asset_json = json.loads((root / "asset" / "asset.json").read_text(encoding="utf-8"))
        assert asset_json["compat"]["input"] == "raw_eeg", asset_json["compat"]
        assert asset_json["compat"]["raw_eeg"] is True
        assert asset_json["compat"]["feature_dim"] == asset_json["method"]["feature_dim"]

        rep = apply_path(root / "asset", data, root / "out")
        print("apply ok:", rep["n_units"], "units,", rep["n_windows"], "windows")
        assert rep["n_units"] == len(ds.units)
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
