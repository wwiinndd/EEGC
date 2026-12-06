"""Variable-duration recordings: report dims and uniform-window validation."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.errors import AsaError  # noqa: E402
from asa.core.preprocess import preprocess_dataset  # noqa: E402
from asa.core.preprocessed_input import validate_preprocessed_bundle  # noqa: E402
from asa.core.readers import read_dataset  # noqa: E402
from asa.tools.preprocess import PreprocessSpec  # noqa: E402


def _edf(path: Path, seconds: float, seed: int) -> None:
    info = mne.create_info(["F3", "C3"], 200.0, "eeg")
    data = np.random.default_rng(seed).normal(scale=1e-4, size=(2, int(200 * seconds)))
    mne.export.export_raw(path, mne.io.RawArray(data, info, verbose="ERROR"),
                          fmt="edf", overwrite=True, verbose="ERROR")


def test_variable_shapes_need_windowing():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _edf(root / "a.edf", 2.0, 1)
        _edf(root / "b.edf", 3.0, 2)
        ds = read_dataset(root)
        out = root / "bundle"
        res = preprocess_dataset(ds, PreprocessSpec(window_s=None), out)
        report = res["report"]
        assert report["dims"] is None, report["dims"]
        assert report["dims_by_unit"] and len(report["dims_by_unit"]) == 2, report
        try:
            validate_preprocessed_bundle(out)
        except AsaError as exc:
            assert exc.code == "F-070", exc
            assert exc.detail.get("reason") == "NON_UNIFORM_SHAPES", exc.detail
        else:
            raise AssertionError("variable-shape bundle must fail validation")

        # A window length makes every unit uniform and validates.
        out2 = root / "bundle2"
        res2 = preprocess_dataset(ds, PreprocessSpec(window_s=1.0, step_s=1.0), out2)
        assert res2["dims"] is not None, res2
        summary = validate_preprocessed_bundle(out2)
        assert summary["dims"] == [2, 200], summary["dims"]
    print("variable-shape preprocessing validation ok")


def test_string_bandpass_parsing():
    for value in ("0.1-40", "0.1–40", "0.1,40", [0.1, 40]):
        assert PreprocessSpec.from_dict({"bandpass": value}).bandpass == (0.1, 40.0)
    print("string bandpass parsing ok")


def main() -> int:
    test_string_bandpass_parsing()
    test_variable_shapes_need_windowing()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
