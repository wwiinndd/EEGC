"""Dataset-level preprocessing: Dataset -> windows on disk (manifest + npz + report).

Lifecycle (R60/R38/R44): preprocessing output lives under
``runs/<flow>/preprocess`` while a flow runs; every artifact write is recorded
in the file ledger (``ledger`` hook). Successful artifacts are normally removed
after the build unless the user kept them; failed preprocessing is cleaned up
right away (only the failure record remains in the ledger/flow).
"""
from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..tools.preprocess import PreprocessSpec, output_channel_names
from .errors import AsaError
from .hashing import sha256_canonical, sha256_file, write_json_atomic
from .readers import Dataset
from .unit_windows import load_windows_for_unit

MANIFEST_FIELDS = ["unit_id", "npz", "subject", "label", "n_windows"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _register(ledger, entry: dict) -> None:
    """Append a ledger entry.

    ``ledger`` may be a JSONL path, a callable, or an object exposing
    ``register(entry)`` / ``append(entry)`` (the storage service can pass its
    own ledger implementation).
    """
    if ledger is None:
        return
    entry = {"schema": "asa.ledger/v1", "ts": _now(), **entry}
    if isinstance(ledger, (str, Path)):
        path = Path(ledger)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return
    for name in ("register", "append", "add"):
        fn = getattr(ledger, name, None)
        if callable(fn):
            fn(entry)
            return
    if callable(ledger):
        ledger(entry)
        return
    raise TypeError("ledger must be a path, callable or object with register/append")


def flow_preprocess_dir(flow) -> Path:
    return Path(flow.dir) / "preprocess"


def preprocess_dataset(
    dataset: Dataset,
    spec: PreprocessSpec,
    out_dir: str | Path | None = None,
    *,
    flow=None,
    ledger=None,
    keep_failed: bool = False,
) -> dict:
    """Write the preprocessing bundle and register it in the ledger."""
    if out_dir is None:
        if flow is None:
            raise AsaError("F-001", "preprocess_dataset requires out_dir or flow",
                           {"reason": "INPUT_INVALID"})
        out_dir = flow_preprocess_dir(flow)
    out_dir = Path(out_dir)
    data_dir = out_dir / "preprocessed"
    data_dir.mkdir(parents=True, exist_ok=True)
    flow_id = getattr(flow, "flow_id", None)
    spec_sha256 = sha256_canonical(spec.to_dict())
    # R38/R42: the start row makes the eventual bundle deletable by the flow
    # finalizer even if preprocessing fails midway (ledger-only cleanup).
    _register(ledger, {
        "action": "start", "kind": "preprocess", "flow_id": flow_id,
        "path": str(out_dir), "spec_sha256": spec_sha256,
        "n_units": len(dataset.units),
    })
    rows, errors = [], []
    shapes = set()
    sfreq = dataset.sfreq or 200.0
    out_channels = None
    for unit in dataset.units:
        try:
            X, sfreq_out, names = load_windows_for_unit(
                unit, spec, default_sfreq=sfreq, source_format=dataset.source_format,
                fallback_channels=dataset.channels)
            if out_channels is None:
                out_channels = output_channel_names(names, spec)
            if X.size == 0:
                raise ValueError("empty windows")
            npz_path = data_dir / f"{unit.unit_id}.npz"
            tmp = npz_path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, X=X.astype(np.float32))
            tmp.replace(npz_path)
            shapes.add((int(X.shape[1]), int(X.shape[2])))
            rows.append({
                "unit_id": unit.unit_id,
                "npz": str(npz_path.relative_to(out_dir)),
                "subject": unit.subject,
                "label": unit.label or "",
                "n_windows": len(X),
            })
            sfreq = sfreq_out
        except Exception as exc:  # noqa: BLE001
            errors.append({"unit_id": unit.unit_id, "error": str(exc)})
    manifest = out_dir / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    # ``dims`` is only a single pair when every unit has the same shape.  With
    # ``window_s=None`` and recordings of different durations, shapes differ;
    # store None + per-unit shapes and let validation explain how to fix it.
    dims = None
    if rows:
        unique = sorted(shapes)
        if len(unique) == 1:
            dims = [int(unique[0][0]), int(unique[0][1])]
        else:
            dims = None
    report = {
        "schema": "asa.preprocessed/v1",
        "spec": spec.to_dict(),
        "spec_sha256": sha256_canonical(spec.to_dict()),
        "sfreq": sfreq,
        "n_units": len(rows),
        "n_ok": len(rows),
        "n_errors": len(errors),
        "n_windows": int(sum(r["n_windows"] for r in rows)),
        "dims": dims,
        "dims_by_unit": ([f"{c}x{t}" for c, t in sorted(shapes)]
                         if len(shapes) > 1 else None),
        "channels": out_channels,
        "errors": errors,
        "created_at": _now(),
    }
    report_path = write_json_atomic(out_dir / "report.json", report)
    status = "ok" if not errors else ("partial" if rows else "failed")
    result = {
        "out_dir": str(out_dir),
        "manifest": str(manifest),
        "report": report,
        "status": status,
        "manifest_sha256": sha256_file(manifest),
        "report_sha256": sha256_file(report_path),
        "spec_sha256": report["spec_sha256"],
        "n_ok": len(rows),
        "n_errors": len(errors),
        "dims": dims,
        "sfreq": sfreq,
    }
    _register(ledger, {
        "action": "create", "kind": "preprocess", "flow_id": flow_id,
        "path": str(out_dir), "status": status,
        "manifest_sha256": result["manifest_sha256"],
        "report_sha256": result["report_sha256"],
        "n_ok": len(rows), "n_errors": len(errors),
    })
    if flow is not None and hasattr(flow, "event"):
        flow.event("preprocess", out_dir=str(out_dir), status=status,
                   manifest_sha256=result["manifest_sha256"], n_ok=len(rows),
                   n_errors=len(errors))
    if not rows:
        if not keep_failed:
            cleanup_preprocess(out_dir, ledger=ledger, flow=flow, reason="preprocess_failed")
        raise AsaError("F-060", f"preprocessing produced no units: {errors[:3]}",
                       {"reason": "PREPROCESS_FAILED", "out_dir": str(out_dir),
                        "n_errors": len(errors)})
    if int(report.get("n_windows") or 0) <= 0:
        raise AsaError("F-060", "preprocessing produced no windows",
                       {"reason": "PREPROCESS_FAILED"})
    # ``dims is None`` with windows > 0 means variable-length units (window left
    # empty); keep the bundle and let validation explain how to fix it.
    return result


def cleanup_preprocess(out_dir: str | Path, *, ledger=None, flow=None,
                       flow_id: str | None = None,
                       reason: str = "flow_cleanup") -> dict:
    """Remove a preprocessing bundle; ledger keeps the removal record.

    ``flow_id`` may be passed explicitly when the caller (``FlowFinalizer``)
    only has the storage ledger and no live ``Flow`` object; the id is then used
    for the ledger row and the flow event is skipped.  The call is idempotent:
    a missing bundle logs the cleanup row with ``cleaned=False``.
    """
    out_dir = Path(out_dir)
    flow_id = flow_id or getattr(flow, "flow_id", None)
    removed = out_dir.exists()
    if removed:
        shutil.rmtree(out_dir)
    _register(ledger, {
        "action": "cleanup", "kind": "preprocess",
        "flow_id": flow_id,
        "path": str(out_dir), "reason": reason,
    })
    if flow is not None and hasattr(flow, "event"):
        flow.event("preprocess_cleaned", out_dir=str(out_dir), reason=reason)
    return {"cleaned": removed, "path": str(out_dir)}


def finalize_preprocess(
    result: dict,
    *,
    keep: bool = False,
    ledger=None,
    flow=None,
    flow_id: str | None = None,
    reason: str = "build_succeeded",
) -> dict:
    """After a build: keep the bundle row or clean it (``keep_preprocess``).

    ``keep=True`` only writes the ``keep`` ledger row (the bundle stays on disk);
    ``keep=False`` delegates to :func:`cleanup_preprocess`, which only removes
    this bundle and records the cleanup row.
    """
    out_dir = result["out_dir"]
    flow_id = flow_id or getattr(flow, "flow_id", None)
    if keep:
        _register(ledger, {
            "action": "keep", "kind": "preprocess",
            "flow_id": flow_id,
            "path": out_dir,
            "manifest_sha256": result.get("manifest_sha256"),
        })
        if flow is not None and hasattr(flow, "event"):
            flow.event("preprocess_kept", out_dir=out_dir)
        return {"kept": True, "path": out_dir}
    return cleanup_preprocess(out_dir, ledger=ledger, flow=flow,
                              flow_id=flow_id, reason=reason)
