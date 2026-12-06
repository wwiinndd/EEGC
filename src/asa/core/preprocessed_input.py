"""Preprocessed-bundle input for builds (R55/R56/R59).

A build may take "流程预处理产物" or "仅预处理应用产物" instead of raw signals.
The bundle is a three-piece set (``preprocessed/*.npz`` + ``manifest.csv`` +
``report.json``, R56). Labels and subjects are *not* assumed to be present:
the user supplies them as a CSV/TSV table (R55.4). Mixing raw signals and
preprocessed products inside one build is rejected (R55.5).

Errors: ``F-070`` with ``detail.reason="PREPROCESSED_INPUT_INVALID"`` for a
missing/inconsistent bundle, ``F-002`` for a spec hash mismatch, and ``F-210``
with ``detail.reason="PREPROCESSED_LABELS_MISSING"`` when the build has no
labels (the tool only warns/prompts; it never guesses labels).
"""
from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .errors import AsaError
from .hashing import sha256_canonical, sha256_file
from .readers import Dataset, read_dataset
from ..tools.preprocess import PreprocessSpec

REPORT_SCHEMA = "asa.preprocessed/v1"
UNIT_COLUMNS = ("unit_id", "unit", "id", "record_id", "record", "stem",
                "file_name", "filename", "file", "name", "unit_name", "record_name")
LABEL_COLUMNS = ("label", "class", "y", "target", "diagnosis",
                 "true_label", "true label", "ground_truth", "gt_label", "class_label")
SUBJECT_COLUMNS = ("subject", "subj", "participant_id", "participant", "sub",
                   "subject_id")


def _invalid(message: str, **detail) -> AsaError:
    return AsaError("F-070", message,
                    {"reason": "PREPROCESSED_INPUT_INVALID", **detail})


def read_label_table(path: str | Path) -> dict:
    """Read a user label table: ``unit_id,label`` (+ optional ``subject``)."""
    path = Path(path)
    if not path.exists():
        raise AsaError("F-070", f"label table not found: {path}",
                       {"reason": "LABEL_TABLE_INVALID"})
    delimiter = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f, delimiter=delimiter))
    except Exception as exc:  # noqa: BLE001
        raise AsaError("F-070", f"cannot read label table {path}: {exc}",
                       {"reason": "LABEL_TABLE_INVALID"}) from exc
    if not rows:
        raise _invalid(f"label table is empty: {path}")
    columns = [c for c in rows[0].keys() if c is not None]
    lowered = {c.strip().lower(): c for c in columns}

    def pick(candidates):
        for name in candidates:
            if name in lowered:
                return lowered[name]
        return None

    unit_col = pick(UNIT_COLUMNS)
    label_col = pick(LABEL_COLUMNS)
    subject_col = pick(SUBJECT_COLUMNS)
    if unit_col is None or label_col is None:
        raise _invalid(
            f"label table needs a unit column ({UNIT_COLUMNS[0]}) and a label column "
            f"({LABEL_COLUMNS[0]}); columns={columns}", columns=columns,
        )
    labels: dict[str, str] = {}
    subjects: dict[str, str] = {}
    n_used = 0
    for row in rows:
        unit = str(row.get(unit_col) or "").strip()
        label = str(row.get(label_col) or "").strip()
        if not unit or not label:
            continue
        n_used += 1
        # The table may key units by full path, file name (``S001.edf``) or
        # stem (``S001``); readers look up stems for raw/EDF inputs.
        keys = {unit}
        try:
            name = Path(unit).name
            stem = Path(unit).stem
            keys.update({name, stem})
        except (OSError, ValueError):
            pass
        for key in keys:
            if key:
                labels[key] = label
                if subject_col:
                    subject = str(row.get(subject_col) or "").strip()
                    if subject:
                        subjects[key] = subject
    if not labels:
        raise _invalid(f"label table has no usable rows: {path}")
    return {"labels": labels, "subjects": subjects, "n_rows": n_used,
            "columns": columns, "path": str(path)}


def validate_preprocessed_bundle(path: str | Path) -> dict:
    """Validate the three-piece bundle and return a summary (R56)."""
    root = Path(path)
    if not root.exists() or not root.is_dir():
        raise _invalid(f"preprocessed bundle is not a directory: {root}")
    manifest = root / "manifest.csv"
    report_path = root / "report.json"
    missing = [p.name for p in (manifest, report_path) if not p.exists()]
    if missing:
        raise _invalid(f"preprocessed bundle is missing: {missing}", missing=missing)
    data_dir = root / "preprocessed"
    npz_files = sorted(data_dir.glob("*.npz")) if data_dir.exists() else []
    if not npz_files:
        raise _invalid(f"preprocessed bundle has no preprocessed/*.npz under {root}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise _invalid(f"invalid report.json: {exc}") from exc
    if report.get("schema") != REPORT_SCHEMA:
        raise _invalid(f"unsupported report schema: {report.get('schema')}",
                       schema=report.get("schema"))
    try:
        with manifest.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception as exc:  # noqa: BLE001
        raise _invalid(f"invalid manifest.csv: {exc}") from exc
    if not rows:
        raise _invalid("manifest.csv has no rows")
    required = ("unit_id", "npz", "subject")
    header = rows[0].keys()
    absent = [c for c in required if c not in header]
    if absent:
        raise _invalid(f"manifest.csv is missing columns: {absent}", missing=absent)

    dims = report.get("dims")
    shapes = set()
    shape_mismatch = []
    n_windows = 0
    ids = set()
    for i, row in enumerate(rows):
        unit_id = str(row.get("unit_id") or "").strip()
        if not unit_id:
            raise _invalid(f"manifest row {i} has no unit_id")
        if unit_id in ids:
            raise _invalid(f"manifest has a duplicated unit_id: {unit_id}")
        ids.add(unit_id)
        npz_path = Path(str(row.get("npz") or ""))
        if not npz_path.is_absolute():
            npz_path = root / npz_path
        if not npz_path.exists():
            raise _invalid(f"manifest references a missing npz: {npz_path}",
                           unit_id=unit_id)
        try:
            X = np.load(npz_path, allow_pickle=False)["X"]
        except Exception as exc:  # noqa: BLE001
            raise _invalid(f"cannot read {npz_path}: {exc}", unit_id=unit_id) from exc
        if X.ndim != 3:
            raise _invalid(f"npz X must be (n_windows, channels, times): {npz_path} -> {X.shape}")
        shape = (int(X.shape[1]), int(X.shape[2]))
        shapes.add(shape)
        if dims and list(shape) != [int(dims[0]), int(dims[1])]:
            shape_mismatch.append((unit_id, list(shape)))
        n_windows += int(X.shape[0])

    if shape_mismatch or (not dims and len(shapes) > 1):
        if len(shapes) > 1:
            sample = ", ".join(f"{c}x{t}" for c, t in sorted(shapes)[:5])
            raise _invalid(
                "units have different (channels, samples) shapes while 窗长/步长 "
                f"was left empty ({sample}); set 窗长/步长 (e.g. 10 / 10) so every "
                "unit yields uniform windows",
                reason="NON_UNIFORM_SHAPES",
                shapes=[f"{c}x{t}" for c, t in sorted(shapes)],
            )
        raise _invalid(
            f"npz dims {shape_mismatch[0][1]} do not match report dims {dims}; "
            "the bundle was produced with inconsistent shapes; set 窗长/步长 "
            "(e.g. 10 / 10) and regenerate",
            reason="NON_UNIFORM_SHAPES", unit_id=shape_mismatch[0][0],
            shapes=[f"{c}x{t}" for c, t in sorted(shapes)],
        )
    if not dims and len(shapes) == 1:
        dims = list(next(iter(shapes)))
    n_units = int(report.get("n_units", len(rows)))
    if n_units != len(rows):
        raise _invalid(f"report n_units={n_units} != manifest rows={len(rows)}")
    if report.get("n_windows") is not None and int(report["n_windows"]) != n_windows:
        raise _invalid(f"report n_windows={report['n_windows']} != npz total={n_windows}")
    spec = report.get("spec")
    spec_sha = report.get("spec_sha256")
    if spec is not None and spec_sha and sha256_canonical(spec) != spec_sha:
        raise AsaError("F-002", "preprocessed report spec sha256 mismatch",
                       {"reason": "HASH_MISMATCH", "path": str(report_path)})
    return {
        "path": str(root),
        "report": report,
        "spec": spec,
        "spec_sha256": spec_sha,
        "sfreq": report.get("sfreq"),
        "dims": dims,
        "channels": report.get("channels"),
        "n_units": len(rows),
        "n_windows": n_windows,
        "manifest_sha256": sha256_file(manifest),
        "report_sha256": sha256_file(report_path),
        "manifest_path": str(manifest),
        "report_path": str(report_path),
    }


def apply_unit_labels(dataset: Dataset, labels: dict[str, str],
                      subjects: dict[str, str] | None = None) -> dict:
    """Attach user labels/subjects to units; returns coverage statistics."""
    labels = {str(k): str(v) for k, v in (labels or {}).items()}
    subjects = {str(k): str(v) for k, v in (subjects or {}).items()}
    matched = 0
    missing = []
    for unit in dataset.units:
        label = labels.get(unit.unit_id)
        if label is None:
            label = labels.get(Path(unit.path).stem)
        if label is not None:
            unit.label = label
            matched += 1
        else:
            missing.append(unit.unit_id)
        subject = subjects.get(unit.unit_id) or subjects.get(Path(unit.path).stem)
        if subject:
            unit.subject = subject
    return {"matched": matched, "missing": missing,
            "n_labels": len(labels), "n_subjects": len(subjects)}


def load_preprocessed_dataset(path: str | Path, *, labels: dict[str, str] | None = None,
                              labels_path: str | Path | None = None,
                              subjects: dict[str, str] | None = None,
                              unit_mapping=None) -> dict:
    """Validate a bundle and read it as a :class:`Dataset` (labels optional)."""
    summary = validate_preprocessed_bundle(path)
    if labels_path is not None:
        table = read_label_table(labels_path)
        labels = {**(labels or {}), **table["labels"]}
        subjects = {**(subjects or {}), **table["subjects"]}
    dataset = read_dataset(path, unit_mapping=unit_mapping)
    coverage = apply_unit_labels(dataset, labels or {}, subjects)
    return {"dataset": dataset, "summary": summary, "labels": labels or {},
            "subjects": subjects or {}, "coverage": coverage,
            "missing_labels": coverage["missing"]}


def _build_spec(name: str, spec, provenance: dict) -> "BuildSpec":
    from .build import BuildSpec

    if spec is None:
        spec = BuildSpec(name=name)
    pp = spec.preprocessing
    # R55.3: the preprocessing artifact is "none" because the input is already
    # windowed; keep window/step for provenance only.
    none_pp = PreprocessSpec(bandpass=None, notch=None, resample_hz=None,
                             window_s=pp.window_s, step_s=pp.step_s)
    return replace(spec, preprocessing=none_pp,
                   provenance={**(spec.provenance or {}), **provenance})


def build_from_preprocessed(
    train_path: str | Path,
    val_path: str | Path | None,
    out_dir: str | Path,
    spec=None,
    *,
    labels: dict[str, str] | None = None,
    labels_path: str | Path | None = None,
    split_choice: dict | None = None,
    unit_mapping=None,
    label_names: dict | None = None,
):
    """Build an asset from preprocessed bundles (R55).

    ``val_path`` selects the manual two-path (holdout) build; otherwise a split
    choice (default ``holdout``) is frozen over the single bundle's records.
    """
    from .build import build_asset, build_asset_from_split_plan
    from .records import records_from_dataset
    from .split_plan import materialize_and_freeze

    labels = dict(labels or {})
    subjects: dict[str, str] = {}
    if labels_path is not None:
        table = read_label_table(labels_path)
        labels = {**labels, **table["labels"]}
        subjects = table["subjects"]
    train = validate_preprocessed_bundle(train_path)
    train_loaded = load_preprocessed_dataset(train_path, labels=labels,
                                             subjects=subjects,
                                             unit_mapping=unit_mapping)
    bundles = {"train": train}
    sources = {"train": train["path"]}
    provenance = {
        "input_type": "preprocessed",
        "preprocessing_manifest_sha256": train["manifest_sha256"],
        "preprocessing_report_sha256": train["report_sha256"],
        "preprocessing_spec_sha256": train["spec_sha256"],
    }
    missing = train_loaded["missing_labels"]
    datasets = {"train": train_loaded["dataset"]}

    if val_path is not None:
        # R55.5: never mix raw signals with preprocessed products in one build.
        try:
            val = validate_preprocessed_bundle(val_path)
        except AsaError as exc:
            raise _invalid(
                "manual build mixes input types: train is preprocessed but the "
                f"other path is not ({val_path})",
                mixed_input=True,
            ) from exc
        val_loaded = load_preprocessed_dataset(val_path, labels=labels,
                                               subjects=subjects,
                                               unit_mapping=unit_mapping)
        bundles["val"] = val
        sources["val"] = val["path"]
        datasets["val"] = val_loaded["dataset"]
        missing = missing + val_loaded["missing_labels"]
        provenance.update({
            "preprocessing_manifest_sha256_val": val["manifest_sha256"],
            "preprocessing_report_sha256_val": val["report_sha256"],
            "preprocessing_spec_sha256_val": val["spec_sha256"],
        })

    if missing:
        raise AsaError("F-210",
                       "preprocessed input has units without labels; provide a label table "
                       f"(unit_id,label). Missing examples: {missing[:5]}",
                       {"reason": "PREPROCESSED_LABELS_MISSING",
                        "missing": missing[:20], "n_missing": len(missing)})

    name = Path(out_dir).name
    build_spec = _build_spec(name, spec, provenance)
    # R58: display names are metadata only; class codes stay the labels.
    display = dict(getattr(spec, "label_display", None) or {})
    display.update({str(k): str(v) for k, v in (label_names or {}).items()})
    build_spec.label_display = display
    if val_path is not None:
        result = build_asset(datasets["train"], datasets["val"], out_dir, build_spec)
    else:
        records = records_from_dataset(datasets["train"])
        choice = split_choice or {"mode": "holdout"}
        out_path = Path(out_dir)
        frozen = materialize_and_freeze(records, choice,
                                        out_path.parent / f"{out_path.name}-split")
        result = build_asset_from_split_plan(datasets["train"], frozen["path"], out_dir,
                                             build_spec)
    result["input"] = {
        "train": {"path": bundles["train"]["path"],
                  "manifest_sha256": bundles["train"]["manifest_sha256"],
                  "report_sha256": bundles["train"]["report_sha256"]},
        "val": ({"path": bundles["val"]["path"],
                 "manifest_sha256": bundles["val"]["manifest_sha256"],
                 "report_sha256": bundles["val"]["report_sha256"]}
                if "val" in bundles else None),
    }
    result["labels"] = {"n_labels": len(labels), "n_missing": len(missing),
                        "n_subject_overrides": len(subjects)}
    result["provenance"] = provenance
    return result
