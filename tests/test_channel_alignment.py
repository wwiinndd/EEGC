"""Heterogeneous channel alignment (real-world mixed montages)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.build import extract_dataset_windows  # noqa: E402
from asa.core.channels import align_raw_units, channel_key  # noqa: E402
from asa.core.errors import AsaError  # noqa: E402
from asa.core.readers import Dataset, Unit, read_dataset  # noqa: E402
from asa.tools.preprocess import PreprocessSpec  # noqa: E402


def _write_edf(path: Path, channels: list[str], *, sfreq: float = 200.0,
               seconds: float = 1.0, offset: float = 0.0) -> None:
    import mne

    info = mne.create_info(channels, sfreq, "eeg")
    data = np.vstack([
        np.full(int(sfreq * seconds), offset + 10.0 * (i + 1), dtype="float32")
        for i in range(len(channels))
    ])
    raw = mne.io.RawArray(data, info, verbose="ERROR")
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose="ERROR")


def test_channel_key_normalization():
    assert channel_key("EEG FP1-REF") == "FP1"
    assert channel_key("FP1") == "FP1"
    assert channel_key("EEG C3-LE") == "C3"
    assert channel_key("EEG 26-REF") == "26"
    assert channel_key("BURSTS") == "BURSTS"
    assert channel_key("EEG FP1-REF") != channel_key("EEG FP2-REF")
    print("channel key normalization ok")


def test_intersection_alignment_and_windows():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_edf(root / "a.edf", ["F3", "F4", "C3", "C4"])
        _write_edf(root / "b.edf", ["C3", "F3", "F4"])
        _write_edf(root / "c.edf", ["F3", "C3"])
        labels = {"a": "0", "b": "1", "c": "0"}
        ds = read_dataset(root, labels=labels)
        assert ds.alignment is not None
        al = ds.alignment
        assert al["n_channels"] == 2, al
        assert al["raw_counts"] == {"2": 1, "3": 1, "4": 1}, al
        assert al["dropped"] == {"a": 2, "b": 1}, al
        assert [u.meta["pick_channels"] for u in ds.units] == [
            ["F3", "C3"], ["F3", "C3"], ["F3", "C3"]]
        blocks, ys, subjects, sfreq = extract_dataset_windows(
            ds, PreprocessSpec(window_s=0.5, step_s=0.5))
        shapes = {(b.shape[1], b.shape[2]) for b in blocks}
        assert shapes == {(2, 100)}, shapes
        assert ys == ["0", "1", "0"]
    print("intersection alignment + uniform windows ok")


def test_same_count_different_order_uses_first_unit_order():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_edf(root / "a.edf", ["F3", "C3", "O1"])
        _write_edf(root / "b.edf", ["O1", "F3", "C3"])
        ds = read_dataset(root, labels={"a": "0", "b": "1"})
        al = ds.alignment
        assert al["n_channels"] == 3 and not al["dropped"], al
        assert [u.meta["pick_channels"] for u in ds.units] == [
            ["F3", "C3", "O1"], ["F3", "C3", "O1"]], [u.meta for u in ds.units]
    print("same-count reorder normalized to first order ok")


def test_disjoint_channels_raise_f211():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_edf(root / "x.edf", ["F3", "C3"])
        _write_edf(root / "y.edf", ["P3", "O1"])
        try:
            read_dataset(root)
        except AsaError as exc:
            assert exc.code == "F-211", exc
            assert exc.detail.get("reason") == "CHANNEL_INCONSISTENT", exc.detail
            assert exc.detail.get("sample_channels"), exc.detail
            return
        raise AssertionError("disjoint channel sets must raise F-211")


def test_build_shape_guard_for_non_raw_units():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        a = root / "a.npz"
        b = root / "b.npz"
        np.savez(a, X=np.zeros((1, 3, 50), dtype="float32"))
        np.savez(b, X=np.zeros((1, 2, 50), dtype="float32"))
        units = [
            Unit("a", a, "S1", "0", {"kind": "array", "row": 0, "n_channels": 3}),
            Unit("b", b, "S2", "1", {"kind": "array", "row": 0, "n_channels": 2}),
        ]
        ds = Dataset(units=units, source_format="array_npz")
        try:
            extract_dataset_windows(ds, PreprocessSpec(window_s=None))
        except AsaError as exc:
            assert exc.code == "F-211", exc
            assert exc.detail.get("reason") == "CHANNEL_SHAPE_MISMATCH", exc.detail
            return
        raise AssertionError("mixed channels in array units must raise F-211")


def test_inventory_reports_channel_distribution():
    from asa.core.records import build_inventory, records_from_dataset

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_edf(root / "a.edf", ["F3", "F4", "C3", "C4"])
        _write_edf(root / "b.edf", ["F3", "C3"])
        ds = read_dataset(root, labels={"a": "0", "b": "1"})
        inv = build_inventory(ds, records_from_dataset(ds))
        assert inv["channels"] == ["F3", "C3"], inv
        assert inv["channel_counts"] == {"2": 1, "4": 1}, inv
        assert inv["alignment"]["n_channels"] == 2, inv["alignment"]
        rows = records_from_dataset(ds)
        assert [r.get("n_channels") for r in rows] == [2, 2], rows
    print("inventory channel distribution ok")


def test_restrict_to_asset_channels():
    from asa.core.channels import restrict_to_channels

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_edf(root / "a.edf", ["F3", "F4", "C3", "C4"])
        _write_edf(root / "b.edf", ["F3", "C3"])
        ds = read_dataset(root, labels={"a": "0", "b": "1"})
        # Asset trained on a subset/order: re-point both units.
        picked = restrict_to_channels(ds.units, ["EEG C3-REF", "EEG F3-REF"])
        assert picked == ["EEG C3-REF", "EEG F3-REF"]
        assert [u.meta["pick_channels"] for u in ds.units] == [["C3", "F3"], ["C3", "F3"]]
        try:
            restrict_to_channels(ds.units, ["F3", "C4"])
        except AsaError as exc:
            assert exc.code == "F-272", exc
            assert exc.detail.get("missing_channels") == ["C4"], exc.detail
        else:
            raise AssertionError("missing asset channel must raise F-272")
    print("apply-time asset channel restriction ok")


def main() -> int:
    test_channel_key_normalization()
    test_intersection_alignment_and_windows()
    test_same_count_different_order_uses_first_unit_order()
    test_disjoint_channels_raise_f211()
    test_build_shape_guard_for_non_raw_units()
    test_inventory_reports_channel_distribution()
    test_restrict_to_asset_channels()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
