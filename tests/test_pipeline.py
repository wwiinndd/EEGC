"""Smoke test: preprocess -> preprocessed bundle -> build -> apply."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.apply import apply_path  # noqa: E402
from asa.core.build import BuildSpec, build_asset  # noqa: E402
from asa.core.preprocess import preprocess_dataset  # noqa: E402
from asa.core.readers import Dataset, read_dataset  # noqa: E402
from asa.core.split import loso_folds, manual_train_val, subject_folds  # noqa: E402
from asa.tools.preprocess import PreprocessSpec  # noqa: E402


def make_npz(path: Path, n_subjects=15, per_subject=3) -> None:
    rng = np.random.default_rng(0)
    X, y, sub = [], [], []
    for s in range(n_subjects):
        for k in range(per_subject):
            label = (s + k) % 2
            t = np.arange(600) / 200.0
            amp = 3.0 if label else 0.4
            X.append(amp * np.sin(2 * np.pi * 10 * t)[None, :] + rng.normal(0, 1, (4, 600)))
            y.append(label)
            sub.append(f"S{s:03d}")
    np.savez(path, X=np.stack(X), labels=np.array(y), subjects=np.array(sub), sfreq=200.0)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        make_npz(root / "all.npz")
        ds = read_dataset(root / "all.npz")
        train_units = [u for u in ds.units if u.subject < "S010"]
        val_units = [u for u in ds.units if u.subject >= "S010"]
        train = Dataset(train_units, ds.source_format, ds.sfreq)
        val = Dataset(val_units, ds.source_format, ds.sfreq)

        # folds
        assert len(subject_folds(train, k=5)) == 5
        assert len(loso_folds(train)) == len({u.subject for u in train.units})

        spec = PreprocessSpec(window_s=None, step_s=None)
        pp = preprocess_dataset(train, spec, root / "prep")
        print("preprocess ok:", pp["report"]["n_units"], "units,", pp["report"]["n_errors"], "errors")
        assert pp["report"]["n_errors"] == 0
        prep_ds = read_dataset(root / "prep")
        assert len(prep_ds.units) == len(train.units)

        res = build_asset(prep_ds, val, root / "asset", BuildSpec(name="prep-build"))
        print("build ok:", res["plan"], round(res["metrics"]["balanced_accuracy"], 3))

        rep = apply_path(root / "asset", root / "prep", root / "out")
        print("apply ok:", rep["n_units"], "units")
        assert rep["n_units"] == len(train.units)

        # manual split disjoint check
        np.savez(root / "train.npz", X=np.stack([np.zeros((4, 600))]), labels=np.array([0]), subjects=np.array(["A"]), sfreq=200.0)
        np.savez(root / "val.npz", X=np.stack([np.zeros((4, 600))]), labels=np.array([0]), subjects=np.array(["A"]), sfreq=200.0)
        try:
            manual_train_val(root / "train.npz", root / "val.npz")
            raise AssertionError("expected F-032")
        except Exception as exc:  # noqa: BLE001
            assert getattr(exc, "code", "") == "F-032", exc
            print("overlap guard ok: F-032")
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
