"""Unified dataset readers: every native format becomes Unit/Dataset."""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .channels import align_raw_units
from .errors import AsaError

RAW_SUFFIXES = {".edf", ".bdf"}
EEGLAB_SUFFIXES = {".set"}
ARRAY_SUFFIXES = {".npz", ".npy"}
UNIT_KINDS = ("auto", "recording", "file", "trial", "epoch", "window", "segment")
ARRAY_MODES = ("passthrough", "single")
BIDS_LABEL_COLUMNS = ("label", "group", "diagnosis", "class", "condition", "phenotype")

#: One-entry npz cache: feature-array apply creates one unit per row, so
#: re-reading the whole npz for every row makes large caches unusable.  The
#: cached file object is reused until the path/mtime/size changes.
_NPZ_CACHE: dict[tuple[str, int, int], dict] = {}


def _load_npz(path: Path):
    """Return a materialised ``{key: ndarray}`` for an npz file.

    ``np.load`` returns a lazy ``NpzFile``; every ``f[key]`` re-reads the zip
    member.  Materialising once is what makes one-unit-per-row apply usable.
    """
    try:
        st = path.stat()
        key = (str(path.resolve()), st.st_mtime_ns, int(st.st_size))
    except OSError:
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    data = _NPZ_CACHE.get(key)
    if data is None:
        _NPZ_CACHE.clear()
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        _NPZ_CACHE[key] = data
    return data


def clear_npz_cache() -> None:
    """Drop the one-entry npz cache (used by long-lived processes/tests)."""
    _NPZ_CACHE.clear()


@dataclass
class Unit:
    unit_id: str
    path: Path
    subject: str
    label: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class UnitMapping:
    """Profile/Supervisor decides what a unit is and how arrays pass through.

    - ``unit``: ``recording``/``trial``/``epoch``/``window``/``segment`` or
      ``auto`` (inferred from the format);
    - ``array``: ``passthrough`` keeps one unit per array row (arrays are
      already windowed feature/signal blocks); ``single`` treats the whole
      array as one unit;
    - ``label_column``: BIDS ``participants.tsv`` column used for labels.
    """

    unit: str = "auto"
    array: str = "passthrough"
    label_column: str | None = None

    @classmethod
    def from_dict(cls, obj) -> "UnitMapping":
        if obj is None:
            return cls()
        if isinstance(obj, cls):
            return obj
        if not isinstance(obj, dict):
            raise AsaError("F-001", "unit_mapping must be an object", {"reason": "INPUT_INVALID"})
        unit = str(obj.get("unit", "auto") or "auto")
        array = str(obj.get("array", "passthrough") or "passthrough")
        if unit not in UNIT_KINDS:
            raise AsaError("F-001", f"unsupported unit mapping: {unit!r}",
                           {"reason": "INPUT_INVALID", "allowed": list(UNIT_KINDS)})
        if array not in ARRAY_MODES:
            raise AsaError("F-001", f"unsupported array mapping: {array!r}",
                           {"reason": "INPUT_INVALID", "allowed": list(ARRAY_MODES)})
        return cls(unit=unit, array=array, label_column=obj.get("label_column"))

    def to_dict(self) -> dict:
        return {"unit": self.unit, "array": self.array, "label_column": self.label_column}


@dataclass
class Dataset:
    units: list[Unit]
    source_format: str
    sfreq: float | None = None
    channels: list[str] | None = None
    classes: list[str] | None = None
    label_map: dict | None = None
    unit_mapping: dict | None = None
    #: Channel-alignment record for raw/eeglab/BIDS datasets (see ``channels.py``).
    alignment: dict | None = None


def _mapping(unit_mapping) -> UnitMapping:
    return UnitMapping.from_dict(unit_mapping)


def _unit_kind(mapping: UnitMapping, default: str) -> str:
    if mapping.unit in ("file",):
        return "recording"
    return mapping.unit if mapping.unit != "auto" else default


def _subject_from_name(path: Path) -> str:
    return path.stem.split("_")[0]


_BIDS_SUBJECT = re.compile(r"(?:^|_)sub-([A-Za-z0-9]+)")


def _subject_from_bids_name(path: Path) -> str:
    m = _BIDS_SUBJECT.search(path.stem)
    return m.group(1) if m else _subject_from_name(path)


def read_participants(root: str | Path, label_column: str | None = None) -> dict[str, str]:
    """Parse ``participants.tsv`` labels (R66: BIDS label source).

    Returns ``{participant_id: label}``. The participant id is normalised
    without the ``sub-`` prefix so it matches :func:`_subject_from_bids_name`.
    """
    root = Path(root)
    path = root / "participants.tsv"
    if not path.exists():
        raise AsaError("F-010", f"participants.tsv not found: {path}", {"reason": "READ_ERROR"})
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not rows:
        return {}
    columns = list(rows[0].keys())
    col = label_column
    if col is None:
        for candidate in BIDS_LABEL_COLUMNS:
            if candidate in columns and any(r.get(candidate) for r in rows):
                col = candidate
                break
    if col is not None and col not in columns:
        raise AsaError("F-010", f"participants.tsv has no column {col!r}",
                       {"reason": "READ_ERROR", "columns": columns})
    out: dict[str, str] = {}
    for row in rows:
        pid = (row.get("participant_id") or "").strip()
        if not pid:
            continue
        if pid.lower().startswith("sub-"):
            pid = pid[4:]
        if col is None:
            continue
        value = (row.get(col) or "").strip()
        if value:
            out[pid] = value
    return out


def _find_files(root: Path, suffixes: set[str]) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in suffixes)


def detect_format(path: Path) -> str:
    if path.is_dir():
        if (path / "manifest.csv").exists() and (path / "report.json").exists():
            return "preprocessed"
        if (path / "participants.tsv").exists():
            return "bids"
        files = list(path.rglob("*"))
        if any(f.suffix.lower() in RAW_SUFFIXES for f in files):
            return "raw"
        if any(f.suffix.lower() in EEGLAB_SUFFIXES for f in files):
            return "eeglab"
        if any(f.suffix.lower() == ".npz" for f in files):
            return "array_npz"
        if any(f.suffix.lower() == ".npy" for f in files):
            return "array_npy"
        raise ValueError(f"cannot detect dataset format in {path}")
    suffix = path.suffix.lower()
    if suffix in RAW_SUFFIXES:
        return "raw"
    if suffix in EEGLAB_SUFFIXES:
        return "eeglab"
    if suffix == ".npz":
        return "array_npz"
    if suffix == ".npy":
        return "array_npy"
    raise ValueError(f"unsupported file format: {suffix}")


def _open_raw(path: Path, preload: bool):
    """Open an EDF/BDF/SET file (single implementation for data + names)."""
    import mne

    if path.suffix.lower() == ".bdf":
        raw = mne.io.read_raw_bdf(str(path), preload=preload, verbose="ERROR")
    elif path.suffix.lower() == ".edf":
        raw = mne.io.read_raw_edf(str(path), preload=preload, verbose="ERROR")
    elif path.suffix.lower() == ".set":
        raw = mne.io.read_raw_eeglab(str(path), preload=preload, verbose="ERROR")
    else:
        raise ValueError(f"unsupported raw format: {path.suffix}")
    try:
        raw.pick("eeg")
    except Exception:  # noqa: BLE001 - keep whatever channels exist
        pass
    return raw


def _read_header_channels(path: Path) -> list[str] | None:
    """Real channel names from a raw/SET header (no data loaded)."""
    try:
        raw = _open_raw(path, preload=False)
        names = list(raw.ch_names)
        raw.close()
        return names
    except Exception:  # noqa: BLE001 - names are optional; data load reports errors
        return None


def _first_channels(files) -> list[str] | None:
    return _read_header_channels(files[0]) if files else None


def read_dataset(
    path: str | Path,
    labels: dict[str, str] | None = None,
    unit_mapping: UnitMapping | dict | None = None,
) -> Dataset:
    path = Path(path)
    mapping = _mapping(unit_mapping)
    fmt = detect_format(path)
    labels = labels or {}
    if fmt == "raw":
        files = [path] if path.is_file() else _find_files(path, RAW_SUFFIXES)
        units = [
            Unit(
                unit_id=f.stem,
                path=f,
                subject=_subject_from_name(f),
                label=labels.get(str(f)) or labels.get(f.stem),
                meta={"reader": f.suffix.lower().lstrip("."), "unit_kind": _unit_kind(mapping, "recording")},
            )
            for f in files
        ]
        alignment = align_raw_units(units)
        return Dataset(units=units, source_format="raw", label_map=labels,
                       unit_mapping=mapping.to_dict(),
                       channels=(alignment or {}).get("common_channels"),
                       alignment=alignment)
    if fmt == "eeglab":
        files = [path] if path.is_file() else _find_files(path, EEGLAB_SUFFIXES)
        units = [
            Unit(unit_id=f.stem, path=f, subject=_subject_from_name(f),
                 label=labels.get(str(f)) or labels.get(f.stem),
                 meta={"reader": "set", "unit_kind": _unit_kind(mapping, "recording")})
            for f in files
        ]
        alignment = align_raw_units(units)
        return Dataset(units=units, source_format="eeglab", label_map=labels,
                       unit_mapping=mapping.to_dict(),
                       channels=(alignment or {}).get("common_channels"),
                       alignment=alignment)
    if fmt == "bids":
        participants: dict[str, str] = {}
        if (path / "participants.tsv").exists():
            participants = read_participants(path, mapping.label_column)
        units = []
        for f in _find_files(path, RAW_SUFFIXES | EEGLAB_SUFFIXES):
            subject = _subject_from_bids_name(f)
            label = labels.get(str(f)) or labels.get(f.stem) or participants.get(subject)
            units.append(Unit(unit_id=f.stem, path=f, subject=subject, label=label,
                              meta={"reader": f.suffix.lower().lstrip("."), "reader_kind": "bids",
                                    "unit_kind": _unit_kind(mapping, "recording")}))
        alignment = align_raw_units(units)
        return Dataset(units=units, source_format="bids", label_map=participants or labels,
                       unit_mapping=mapping.to_dict(),
                       channels=(alignment or {}).get("common_channels"),
                       alignment=alignment)
    if fmt == "preprocessed":
        return _read_preprocessed(path, mapping, labels=labels)
    if fmt in ("array_npz", "array_npy"):
        return _read_array(path, fmt, mapping)
    raise ValueError(f"unsupported format: {fmt}")


def _resolve_array_path(path: Path, fmt: str) -> Path:
    """A directory of NumPy arrays: pick the unambiguous member or explain."""
    if not path.is_dir():
        return path
    suffix = ".npz" if fmt == "array_npz" else ".npy"
    direct = sorted(p for p in path.iterdir()
                    if p.is_file() and p.suffix.lower() == suffix)
    if len(direct) == 1:
        return direct[0]
    named = next((p for p in direct if p.name.lower() == f"data{suffix}"), None)
    if named is not None:
        return named
    if direct:
        raise AsaError(
            "F-010",
            f"directory contains multiple {suffix} files; choose one: "
            + ", ".join(p.name for p in direct[:8]),
            {"reason": "AMBIGUOUS_ARRAY_DIR",
             "files": [p.name for p in direct[:20]]})
    subdirs = sorted(p.name for p in path.iterdir() if p.is_dir())
    hint = (f" choose one of the dataset subdirectories: {', '.join(subdirs[:8])}"
            if subdirs else "")
    raise AsaError(
        "F-010",
        f"directory contains no direct {suffix} file;{hint or ' choose a dataset directory or file'}",
        {"reason": "NO_ARRAY_FILE", "subdirs": subdirs[:20]})


def _read_array(path: Path, fmt: str, mapping: UnitMapping) -> Dataset:
    path = _resolve_array_path(path, fmt)
    if fmt == "array_npz":
        data = _load_npz(path)
        X = np.asarray(data["X"])
        sfreq = float(data["sfreq"]) if "sfreq" in data else None
        subjects = np.asarray(data["subjects"]) if "subjects" in data else np.array([f"S{i:03d}" for i in range(len(X))])
        labels = np.asarray(data["labels"]) if "labels" in data else (np.asarray(data["y"]) if "y" in data else None)
        ids = np.asarray(data["unit_ids"]) if "unit_ids" in data else np.arange(len(X))
        channels = list(data["channels"]) if "channels" in data else None
        sessions = np.asarray(data["sessions"]) if "sessions" in data else None
    else:
        root = path.parent
        X = np.load(path)
        lab_path = root / "labels.npy"
        sub_path = root / "subjects.npy"
        labels = np.load(lab_path) if lab_path.exists() else None
        subjects = np.load(sub_path) if sub_path.exists() else np.array([f"S{i:03d}" for i in range(len(X))])
        ids = np.arange(len(X))
        sfreq = None
        channels = None
        sessions = None
    if mapping.array == "single":
        unique_labels = {str(v) for v in labels} if labels is not None else set()
        unique_subjects = {str(v) for v in subjects}
        units = [Unit(
            unit_id=path.stem,
            path=path,
            subject=unique_subjects.pop() if len(unique_subjects) == 1 else "all",
            label=unique_labels.pop() if len(unique_labels) == 1 else None,
            meta={"kind": "array", "row": None, "array_mode": "single",
                  "unit_kind": _unit_kind(mapping, "recording")},
        )]
        return Dataset(units=units, source_format=fmt, sfreq=sfreq, channels=channels,
                       label_map=None, unit_mapping=mapping.to_dict())
    units = [
        Unit(unit_id=str(ids[i]), path=path, subject=str(subjects[i]),
             label=str(labels[i]) if labels is not None else None,
             meta={"row": i, "kind": "array", "array_mode": "passthrough",
                   "session": (str(sessions[i]) if sessions is not None else None),
                   "unit_kind": _unit_kind(mapping, "trial")})
        for i in range(len(X))
    ]
    return Dataset(units=units, source_format=fmt, sfreq=sfreq, channels=channels,
                   unit_mapping=mapping.to_dict())


def _read_preprocessed(root: Path, mapping: UnitMapping | None = None,
                       labels: dict[str, str] | None = None) -> Dataset:
    mapping = mapping or UnitMapping()
    labels = labels or {}
    manifest = root / "manifest.csv"
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    units = []
    for i, row in enumerate(rows):
        npz_path = Path(row.get("npz") or row.get("path") or "")
        if not npz_path.is_absolute():
            npz_path = root / npz_path
        unit_id = row.get("unit_id") or row.get("id") or f"row{i}"
        label = labels.get(str(unit_id)) or labels.get(npz_path.stem) or (row.get("label") or None)
        units.append(
            Unit(
                unit_id=unit_id,
                path=npz_path,
                subject=row.get("subject") or f"S{i:03d}",
                label=label,
                meta={"kind": "preprocessed", "n_windows": row.get("n_windows"),
                      "unit_kind": _unit_kind(mapping, "window")},
            )
        )
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    return Dataset(units=units, source_format="preprocessed", sfreq=report.get("sfreq"),
                   channels=report.get("channels"), unit_mapping=mapping.to_dict())


def load_unit_signal(unit: Unit) -> tuple[np.ndarray, float, list[str]]:
    """Load one raw/SET/BIDS unit as a continuous ``(n_channels, n_times)`` signal.

    Unlike :func:`load_unit_windows`, this does **not** window or resample.  The
    native sampling rate and real header channel names are returned so callers
    can run ``apply_preprocessing`` on the continuous signal before slicing
    windows (the research order: select/derive -> filter/notch -> resample ->
    window).
    """
    if unit.meta.get("kind") in ("array", "preprocessed"):
        raise ValueError(f"load_unit_signal is only for raw/SET/BIDS units: {unit.unit_id}")
    raw = _open_raw(unit.path, preload=True)
    names = list(raw.ch_names)
    native_sfreq = float(raw.info["sfreq"])
    data = raw.get_data()  # (C, T)
    raw.close()
    unit.meta["channels"] = names
    unit.meta["sfreq"] = native_sfreq
    return data, native_sfreq, names


def load_unit_windows(unit: Unit, sfreq: float | None, window_s: float | None, step_s: float | None,
                      *, return_channel_names: bool = False):
    """Return ``(n_windows, n_channels, n_times)``; optionally also channel names.

    Array/preprocessed inputs pass through unchanged (``array="passthrough"``:
    each row is one unit; ``array="single"``: the whole array is one unit).
    For raw/SET inputs this is the legacy *window-first* reader: it optionally
    resamples the whole recording and slices windows.  Build/apply now use
    :func:`load_unit_signal` + ``tools.preprocess.window_signal`` for native
    inputs so filtering happens on the continuous signal; this function remains
    for array/preprocessed inputs and for inspection/count helpers.
    """
    kind = unit.meta.get("kind")
    if kind == "array" or kind == "preprocessed":
        data = _load_npz(unit.path)
        row = unit.meta.get("row")
        if "X" in data:
            # Select the row before the float64 cast: converting the whole
            # (n, dim) matrix per unit was the dominant cost for large caches.
            if kind == "array" and row is not None:
                X = np.asarray(data["X"][row], dtype=np.float64)[None, ...]
            else:
                X = np.asarray(data["X"], dtype=np.float64)
        else:
            X = np.asarray(data[str(row if row is not None else 0)], dtype=np.float64)
        if X.ndim == 2:
            X = X[None, ...]
        names = unit.meta.get("channels")
        if return_channel_names:
            return X, (list(names) if names is not None else None)
        return X

    raw = _open_raw(unit.path, preload=True)
    unit.meta["sfreq"] = float(raw.info["sfreq"])
    if sfreq and abs(raw.info["sfreq"] - sfreq) > 1e-6:
        raw.resample(sfreq, verbose="ERROR")
    names = list(raw.ch_names)
    unit.meta["channels"] = names
    data = raw.get_data()  # (C, T)
    if not window_s:
        out = data[None, ...]
        return (out, names) if return_channel_names else out
    step = step_s or window_s
    n = int((data.shape[1] - window_s * raw.info["sfreq"]) // (step * raw.info["sfreq"])) + 1
    if n <= 0:
        raise ValueError(f"signal too short for window {window_s}s: {unit.unit_id}")
    win = int(window_s * raw.info["sfreq"])
    stride = int(step * raw.info["sfreq"])
    out = np.stack([data[:, i * stride:i * stride + win] for i in range(n)])
    return (out, names) if return_channel_names else out
