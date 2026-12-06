"""Read-stage artifacts: inventory.json + records.jsonl (R13, R39, R66).

The read stage turns a :class:`~asa.core.readers.Dataset` into two stable
artifacts that downstream stages (Coordinator / Supervisor / build) consume
without re-scanning raw signals:

- ``inventory.json``: dataset summary (formats, counts, classes, subjects,
  detected split, unit kind, sfreq/channels);
- ``records.jsonl``: one line per unit with ``record_id``/``subject``/``label``/
  ``split`` plus file hashes for traceability.

The Coordinator handoff (see ``coordinator_input.py``) deliberately does *not*
copy these raw records: it only carries counts and hashes.
"""
from __future__ import annotations

import json
from pathlib import Path

from .errors import AsaError
from .hashing import sha256_file, write_json_atomic
from .readers import Dataset

SCHEMA_INVENTORY = "asa.inventory/v1"
SCHEMA_RECORDS = "asa.records/v1"
SCHEMA_RECORDS_FILE = "asa.records_file/v1"


def default_unit_kind(dataset: Dataset) -> str:
    mapping = getattr(dataset, "unit_mapping", None) or {}
    unit = (mapping.get("unit") if isinstance(mapping, dict) else None) or "auto"
    if unit != "auto":
        return str(unit)
    fmt = dataset.source_format
    if fmt in ("array_npz", "array_npy"):
        return "trial"
    if fmt == "preprocessed":
        return "window"
    return "recording"


def _label(unit) -> str | None:
    return None if unit.label is None else str(unit.label)


def records_from_dataset(dataset: Dataset, split: dict[str, str] | None = None) -> list[dict]:
    """Build record rows. ``split`` maps ``record_id`` -> ``train|val|all``."""
    split = split or {}
    rows: list[dict] = []
    seen: set[str] = set()
    for unit in dataset.units:
        rid = str(unit.unit_id)
        if rid in seen:
            raise AsaError("F-030", f"duplicate record_id in dataset: {rid}")
        seen.add(rid)
        row = {
            "schema": SCHEMA_RECORDS,
            "record_id": rid,
            "unit_id": rid,
            "subject": str(unit.subject),
            "label": _label(unit),
            "split": split.get(rid) or unit.meta.get("split") or "all",
            "unit_kind": unit.meta.get("unit_kind") or default_unit_kind(dataset),
            "source_format": dataset.source_format,
        }
        for key in ("row", "n_windows", "n_channels"):
            if key in unit.meta:
                row[key] = unit.meta[key]
        rows.append(row)
    return rows


def _counts(values) -> dict:
    out: dict[str, int] = {}
    for v in values:
        key = str(v)
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def build_inventory(dataset: Dataset, records: list[dict] | None = None) -> dict:
    records = records if records is not None else records_from_dataset(dataset)
    splits: dict[str, int] = {}
    for r in records:
        splits[str(r.get("split", "all"))] = splits.get(str(r.get("split", "all")), 0) + 1
    labels = [r["label"] for r in records if r.get("label") is not None]
    subjects = [r["subject"] for r in records]
    return {
        "schema": SCHEMA_INVENTORY,
        "source_format": dataset.source_format,
        "unit_kind": default_unit_kind(dataset),
        "n_records": len(records),
        "n_units": len(records),
        "n_subjects": len(set(subjects)),
        "subjects": sorted(set(subjects)),
        "classes": sorted(set(labels)),
        "class_counts": _counts(labels),
        "subject_counts": _counts(subjects),
        "detected_split": dict(sorted(splits.items())),
        "has_labels": bool(labels),
        "sfreq": dataset.sfreq,
        "channels": dataset.channels,
        "channel_counts": (getattr(dataset, "alignment", None) or {}).get("raw_counts"),
        "alignment": getattr(dataset, "alignment", None),
        "label_map": dataset.label_map,
    }


def write_read_artifacts(    dataset: Dataset,
    out_dir: str | Path,
    split: dict[str, str] | None = None,
    *,
    source: str | None = None,
) -> dict:
    """Write ``inventory.json`` + ``records.jsonl``; return paths and hashes."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = records_from_dataset(dataset, split=split)
    inventory = build_inventory(dataset, records)
    if source is not None:
        inventory["source"] = str(source)
    inventory_path = write_json_atomic(out_dir / "inventory.json", inventory)
    records_path = out_dir / "records.jsonl"
    tmp = records_path.with_name(records_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"schema": SCHEMA_RECORDS_FILE, "n_records": len(records)}, ensure_ascii=False) + "\n")
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(records_path)
    return {
        "inventory_path": str(inventory_path),
        "records_path": str(records_path),
        "inventory": inventory,
        "records": records,
        "inventory_sha256": sha256_file(inventory_path),
        "records_sha256": sha256_file(records_path),
    }


def manual_records(train: Dataset, val: Dataset) -> list[dict]:
    """Records for the manual two-path split (R37/R66), marked train/val."""
    train_rows = records_from_dataset(train, {str(u.unit_id): "train" for u in train.units})
    val_rows = records_from_dataset(val, {str(u.unit_id): "val" for u in val.units})
    seen = {r["record_id"] for r in train_rows}
    dup = seen & {r["record_id"] for r in val_rows}
    if dup:
        raise AsaError("F-030", f"duplicate record ids across train/val roots: {sorted(dup)[:5]}",
                       {"reason": "SPLIT_INFEASIBLE", "record_ids": sorted(dup)[:10]})
    return train_rows + val_rows


def write_manual_read_artifacts(
    train: Dataset,
    val: Dataset,
    out_dir: str | Path,
    *,
    source: str | None = None,
) -> dict:
    """Write inventory/records for a manual train/val pair."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = manual_records(train, val)
    combined = Dataset(
        units=list(train.units) + list(val.units),
        source_format=train.source_format,
        sfreq=train.sfreq,
        channels=train.channels,
        classes=train.classes,
        label_map=train.label_map,
        unit_mapping=train.unit_mapping,
    )
    inventory = build_inventory(combined, records)
    if source is not None:
        inventory["source"] = str(source)
    inventory_path = write_json_atomic(out_dir / "inventory.json", inventory)
    records_path = out_dir / "records.jsonl"
    tmp = records_path.with_name(records_path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"schema": SCHEMA_RECORDS_FILE, "n_records": len(records)}, ensure_ascii=False) + "\n")
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(records_path)
    return {
        "inventory_path": str(inventory_path),
        "records_path": str(records_path),
        "inventory": inventory,
        "records": records,
        "inventory_sha256": sha256_file(inventory_path),
        "records_sha256": sha256_file(records_path),
    }


def load_records(path: str | Path) -> list[dict]:
    """Load records.jsonl (skips the header line that carries the schema)."""
    path = Path(path)
    if not path.exists():
        raise AsaError("F-010", f"records file not found: {path}")
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("schema") == SCHEMA_RECORDS_FILE:
                continue
            if obj.get("schema") != SCHEMA_RECORDS:
                raise AsaError("F-001", f"invalid records line in {path}: missing schema")
            rows.append(obj)
    return rows
