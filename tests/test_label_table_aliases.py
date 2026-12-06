"""Label table column aliases: file_name/true_label + extension normalization."""
from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from asa.core.errors import AsaError  # noqa: E402
from asa.core.preprocessed_input import read_label_table  # noqa: E402
from asa.core.readers import read_dataset  # noqa: E402


def test_file_name_and_true_label_columns():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "labels.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["file_name", "true_label", "subject_id"])
            writer.writerow(["S001.edf", "1", "S001"])
            writer.writerow(["S002.edf", "0", "S002"])
        table = read_label_table(path)
        assert table["n_rows"] == 2, table
        # Full file name, plus the stem readers actually look up.
        for key in ("S001.edf", "S001", "S002.edf", "S002"):
            assert key in table["labels"], (key, table["labels"])
        assert table["labels"]["S001"] == "1"
        assert table["labels"]["S002"] == "0"
        assert table["subjects"]["S001"] == "S001"
    print("label aliases ok")


def test_paths_in_unit_column_normalize_to_stem():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "labels.tsv"
        path.write_text(
            "unit_id\tlabel\n"
            "D:/data/raw/S010.edf\t1\n"
            "D:/data/raw/S011.edf\t0\n",
            encoding="utf-8")
        table = read_label_table(path)
        assert table["labels"]["S010"] == "1"
        assert table["labels"]["S011.edf"] == "0"
    print("label path normalization ok")


def test_missing_columns_still_structured():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.csv"
        path.write_text("foo,bar\n1,2\n", encoding="utf-8")
        try:
            read_label_table(path)
        except AsaError as exc:
            assert exc.code == "F-070"
            assert "unit" in exc.message and "label" in exc.message
            return
        raise AssertionError("missing columns should raise F-070")


def test_end_to_end_raw_edf_labels():
    import mne

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "raw"
        root.mkdir()
        for i, (name, value) in enumerate((("S001", 1), ("S002", 0))):
            info = mne.create_info(["A", "B"], 200.0, "eeg")
            data = np.full((2, 400), float(i), dtype="float32")
            raw = mne.io.RawArray(data, info, verbose="ERROR")
            mne.export.export_raw(root / f"{name}.edf", raw, fmt="edf",
                                  overwrite=True, verbose="ERROR")
        labels_csv = Path(tmp) / "labels.csv"
        labels_csv.write_text(
            "file_name,true_label\nS001.edf,1\nS002.edf,0\n", encoding="utf-8")
        table = read_label_table(labels_csv)
        ds = read_dataset(root, labels=table["labels"])
        got = {u.unit_id: u.label for u in ds.units}
        assert got == {"S001": "1", "S002": "0"}, got
    print("raw EDF labels via file_name ok")


def main() -> int:
    test_file_name_and_true_label_columns()
    test_paths_in_unit_column_normalize_to_stem()
    test_missing_columns_still_structured()
    test_end_to_end_raw_edf_labels()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
