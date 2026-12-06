"""Preprocessing-only backend (R51-R53/R52).

Run an asset's frozen preprocessing spec over *native, unprocessed* signals
(EDF/BDF/SET, single file or directory; BIDS directories are accepted when
they contain those files) and write the three-piece bundle. No model is loaded
and no prediction is made.

Rules implemented here:

- only native inputs; array datasets / existing preprocessed bundles are
  rejected with ``F-011`` (``UNSUPPORTED_FORMAT``) (R53.1);
- a ``full`` asset is accepted; only its preprocessing part is used (R52.1);
- ``batch`` / ``single`` / ``segment`` share the same pipeline (R54);
- per-file failures are reported and the batch continues (R52.3); when every
  unit fails the job fails with ``F-060`` **and** the report is still written;
- output is written under the data root first and then *copied* to the user
  location (R52.2); an existing destination is never overwritten
  (``-v2`` suffix instead).
"""
from __future__ import annotations

import csv
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..tools.preprocess import PreprocessSpec, output_channel_names
from .asset import load_asset
from .errors import AsaError
from .hashing import sha256_canonical, sha256_file, write_json_atomic
from .naming import version_suffix_path
from .preprocess import MANIFEST_FIELDS, _register
from .readers import load_unit_windows, read_dataset
from .unit_windows import load_windows_for_unit

NATIVE_FORMATS = ("raw", "eeglab", "bids")
SUPPORTED_SUFFIXES = (".edf", ".bdf", ".set")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _spec_from_asset(asset) -> PreprocessSpec:
    spec = ((asset.raw.get("preprocessing") or {}).get("spec"))
    if not spec:
        raise AsaError("F-273", "asset has no preprocessing spec",
                       {"reason": "ASSET_INVALID", "asset": asset.asset_id})
    return PreprocessSpec.from_dict(spec)


def _check_compat(asset, dataset, spec: PreprocessSpec) -> None:
    """Cheap compat checks (channels/sfreq/window) before touching signals."""
    compat = asset.raw.get("compat") or {}
    compat_window = compat.get("window_s")
    if compat_window is not None and spec.window_s is not None:
        if abs(float(compat_window) - float(spec.window_s)) > 1e-9:
            raise AsaError(
                "F-272",
                f"asset window {compat_window}s != preprocessing window {spec.window_s}s",
                {"reason": "INPUT_INCOMPATIBLE"},
            )
    target = spec.resample_hz or compat.get("sampling_rate_hz")
    if dataset.sfreq and target and abs(float(dataset.sfreq) - float(target)) > 1e-6:
        raise AsaError(
            "F-272",
            f"input sfreq {dataset.sfreq} != asset sfreq {target}",
            {"reason": "INPUT_INCOMPATIBLE"},
        )
    if dataset.channels and compat.get("channels") and not (spec.channels or spec.derive):
        expected = compat["channels"]
        if isinstance(expected, (list, tuple)) and list(map(str, expected)) != list(map(str, dataset.channels)):
            raise AsaError("F-272", "input channels do not match the asset",
                           {"reason": "INPUT_INCOMPATIBLE"})


def _assert_native(dataset, path) -> None:
    if dataset.source_format not in NATIVE_FORMATS:
        raise AsaError(
            "F-011",
            "preprocessing-only accepts native unprocessed formats "
            f"(EDF/BDF/SET); got {dataset.source_format} for {path}",
            {"reason": "UNSUPPORTED_FORMAT", "source_format": dataset.source_format,
             "allowed": list(SUPPORTED_SUFFIXES)},
        )


def _select_units(units, mode: str, unit_id: str | None):
    if mode == "batch":
        return list(units)
    if unit_id:
        chosen = [u for u in units if u.unit_id == unit_id]
        if not chosen:
            raise AsaError("F-272", f"unit_id not found: {unit_id}")
    else:
        chosen = list(units[:1])
    return chosen


def apply_preprocessing_only(
    asset_path: str | Path,
    input_path: str | Path,
    out_dir: str | Path,
    *,
    mode: str = "batch",
    unit_id: str | None = None,
    window_index: int | None = None,
    export_dir: str | Path | None = None,
    ledger=None,
    storage=None,
    flow=None,
) -> dict:
    """Preprocess native signals with the asset's frozen spec (no prediction).

    ``ledger`` may be a JSONL path, callable or a ``StorageManager``-like object;
    ``storage`` is a convenience alias for the latter (R63: ledger registration).
    """
    if ledger is None:
        ledger = storage
    if mode not in ("batch", "single", "segment"):
        raise AsaError("F-270", f"unsupported apply mode: {mode}")
    asset = load_asset(asset_path, require_full=False)
    spec = _spec_from_asset(asset)
    dataset = read_dataset(input_path)
    if not dataset.units:
        raise AsaError("F-272", f"no units found in {input_path}")
    _assert_native(dataset, input_path)
    _check_compat(asset, dataset, spec)

    units = _select_units(dataset.units, mode, unit_id)
    if mode == "segment" and window_index is None:
        raise AsaError("F-272", "segment mode requires window_index")

    sfreq = spec.resample_hz or dataset.sfreq or asset.sampling_rate_hz or 200.0
    out_dir = Path(out_dir)
    data_dir = out_dir / "preprocessed"
    if data_dir.exists():
        shutil.rmtree(data_dir)  # a rerun never mixes stale windows into the bundle
    data_dir.mkdir(parents=True, exist_ok=True)
    rows, errors = [], []
    out_channels = None
    for unit in units:
        try:
            X, sfreq_out, names = load_windows_for_unit(
                unit, spec, default_sfreq=sfreq, source_format=dataset.source_format,
                fallback_channels=dataset.channels)
            if out_channels is None:
                out_channels = output_channel_names(names, spec)
            if mode == "segment":
                if not (0 <= int(window_index) < len(X)):
                    raise ValueError(f"window_index out of range: {window_index} (n={len(X)})")
                X = X[int(window_index):int(window_index) + 1]
            if X.size == 0:
                raise ValueError("empty windows")
            npz_path = data_dir / f"{unit.unit_id}.npz"
            tmp = npz_path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, X=X.astype(np.float32))
            tmp.replace(npz_path)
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
    dims = None
    if rows:
        sample = np.load(out_dir / rows[0]["npz"], allow_pickle=False)["X"]
        dims = [int(sample.shape[1]), int(sample.shape[2])]
    status = "ok" if not errors else ("partial" if rows else "failed")
    report = {
        "schema": "asa.preprocessed/v1",
        "mode": mode,
        "spec": spec.to_dict(),
        "spec_sha256": sha256_canonical(spec.to_dict()),
        "source_asset": {
            "id": asset.asset_id,
            "version": asset.version,
            "asset_class": asset.asset_class,
            "sha256": sha256_file(asset.path),
        },
        "source_input": {"path": str(input_path), "source_format": dataset.source_format},
        "sfreq": float(sfreq),
        "channels": out_channels,
        "input_channels": dataset.channels,
        "n_units": len(rows),
        "n_ok": len(rows),
        "n_errors": len(errors),
        "n_windows": int(sum(r["n_windows"] for r in rows)),
        "dims": dims,
        "status": status,
        "errors": errors,
        "created_at": _now(),
        "note": "preprocessing only: no model was loaded and no prediction was made",
    }
    report_path = write_json_atomic(out_dir / "report.json", report)
    result = {
        "out_dir": str(out_dir),
        "manifest": str(manifest),
        "report": report,
        "report_path": str(report_path),
        "status": status,
        "mode": mode,
        "asset": report["source_asset"],
        "manifest_sha256": sha256_file(manifest),
        "report_sha256": sha256_file(report_path),
        "spec_sha256": report["spec_sha256"],
        "n_ok": len(rows),
        "n_units": len(rows),
        "n_errors": len(errors),
        "n_windows": report["n_windows"],
        "errors": errors,
        "dims": dims,
        "sfreq": float(sfreq),
        "channels": out_channels,
        "input_channels": dataset.channels,
        "units": [r["unit_id"] for r in rows],
    }
    _register(ledger, {
        "action": "create", "kind": "preprocess_only",
        "flow_id": getattr(flow, "flow_id", None),
        "path": str(out_dir), "status": status,
        "asset_id": asset.asset_id, "mode": mode,
        "manifest_sha256": result["manifest_sha256"],
        "report_sha256": result["report_sha256"],
        "n_ok": len(rows), "n_errors": len(errors),
    })
    if flow is not None and hasattr(flow, "event"):
        flow.event("preprocess_only", out_dir=str(out_dir), status=status,
                   asset_id=asset.asset_id, mode=mode, n_ok=len(rows),
                   n_errors=len(errors))

    if export_dir is not None:
        result["export"] = export_preprocessed(out_dir, export_dir,
                                               ledger=ledger, flow=flow,
                                               storage=storage)

    if not rows:
        raise AsaError(
            "F-060",
            f"preprocessing produced no units ({len(errors)} failed); report: {report_path}",
            {"reason": "PREPROCESS_FAILED", "out_dir": str(out_dir),
             "report": str(report_path), "n_errors": len(errors),
             "errors": errors[:5]},
        )
    return result


def export_preprocessed(out_dir: str | Path, dest: str | Path, *,
                        ledger=None, flow=None, storage=None) -> dict:
    """Copy a bundle to the user location (R52.2); never overwrite."""
    if ledger is None:
        ledger = storage
    out_dir = Path(out_dir)
    dest = version_suffix_path(Path(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(out_dir, dest)
    files = []
    for path in sorted(dest.rglob("*")):
        if path.is_file():
            files.append({"path": path.relative_to(dest).as_posix(),
                          "size": path.stat().st_size,
                          "sha256": sha256_file(path)})
    summary = {
        "path": str(dest),
        "files": files,
        "manifest_sha256": sha256_file(dest / "manifest.csv"),
        "report_sha256": sha256_file(dest / "report.json"),
        "n_files": len(files),
    }
    _register(ledger, {
        "action": "export", "kind": "preprocess_only",
        "flow_id": getattr(flow, "flow_id", None),
        "path": str(dest), "source": str(out_dir),
        "manifest_sha256": summary["manifest_sha256"],
        "report_sha256": summary["report_sha256"],
        "n_files": len(files),
    })
    if flow is not None and hasattr(flow, "event"):
        flow.event("preprocess_only_exported", out_dir=str(out_dir), dest=str(dest))
    return summary


def inspect_windows(asset_path: str | Path, input_path: str | Path,
                    *, unit_id: str | None = None) -> dict:
    """List units and their window counts (used by segment selection)."""
    asset = load_asset(asset_path, require_full=False)
    spec = _spec_from_asset(asset)
    dataset = read_dataset(input_path)
    _assert_native(dataset, input_path)
    sfreq = spec.resample_hz or dataset.sfreq or asset.sampling_rate_hz or 200.0
    units = dataset.units
    if unit_id:
        units = [u for u in units if u.unit_id == unit_id]
        if not units:
            raise AsaError("F-272", f"unit_id not found: {unit_id}")
    rows = []
    for unit in units:
        windows = load_unit_windows(unit, sfreq, spec.window_s, spec.step_s)
        rows.append({"unit_id": unit.unit_id, "subject": unit.subject,
                     "n_windows": int(len(windows))})
    return {"schema": "asa.inspect/v1", "asset_id": asset.asset_id,
            "source_format": dataset.source_format, "sfreq": sfreq,
            "spec": spec.to_dict(), "units": rows}
