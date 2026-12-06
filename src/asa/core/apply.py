"""Apply a full asset: modes, label-free adaptation, external evaluation (R54/R84/R92).

Outputs under ``out_dir``:

- ``predictions.csv``: one row per window;
- ``unit_predictions.csv``: one row per unit (mean window probabilities);
- ``report.json``: ``asa.apply/v1``.

Optional user-provided labels produce *reference* metrics (``external_evaluation``).
The naming deliberately avoids "val/dev/test": the numbers are a reference
evaluation supplied by the user and are never used for model selection.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import joblib
import numpy as np

from .adaptation import adapt_and_predict, adaptation_requires_batch, load_adaptation_reference
from .asset import load_asset
from .errors import AsaError
from .hashing import sha256_file, write_json_atomic
from .metrics import compute_metrics
from ..tools.preprocess import PreprocessSpec
from ..tools.features import FEATURES, extract_features, resolve_asset_feature
from .readers import read_dataset
from .unit_windows import load_windows_for_unit




def _json_safe(value):
    """Replace non-finite floats with None so the JSON stays standard.

    A one-class reference table yields NaN AUC/kappa; Python's json writes
    ``NaN`` (non-standard), and the pywebview JS bridge then fails to settle
    the RPC promise (UI stuck at "applying").  Sanitise at the source.
    """
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        try:
            item = value.item()
            return _json_safe(item) if isinstance(item, float) else item
        except Exception:  # noqa: BLE001
            return value
    return value


def _sha256(path: Path) -> str:
    return sha256_file(path)


def _read_reference_labels(labels=None, labels_path=None) -> dict[str, str]:
    """Accept a mapping or a CSV/TSV table (``unit_id,label``; subject optional)."""
    if labels is not None:
        return {str(k): str(v) for k, v in dict(labels).items()}
    if labels_path is None:
        return {}
    from .preprocessed_input import read_label_table

    return read_label_table(labels_path)["labels"]


def _adaptation_group(unit, scope: str) -> str:
    """Group id fed to the label-free transform.

    ``per_subject_session`` assets (SEED) read the optional ``sessions`` array
    from the feature-array input and normalise each subject x session block
    separately; other scopes use the subject id unchanged.
    """
    subject = str(unit.subject)
    if str(scope) in ("per_subject_session", "session"):
        session = (unit.meta or {}).get("session")
        if session:
            return f"{subject}|{session}"
    return subject


def _unit_aggregate(rows, proba, classes):
    """Mean window probability per unit -> unit-level prediction table."""
    out = []
    start = 0
    for unit, indices in rows:
        p = proba[start:start + len(indices)].mean(axis=0)
        start += len(indices)
        idx = int(p.argmax())
        out.append({
            "unit": unit,
            "n_windows": len(indices),
            "predicted": classes[idx],
            "confidence": float(p[idx]),
            "proba": p,
        })
    return out


def _external_evaluation(units, classes: list[str], labels: dict[str, str],
                         labels_source: str | None, display: dict | None = None,
                         seed: int = 0, unit: str = "recording",
                         n_boot: int = 2000) -> dict:
    """Reference metrics from user labels; never named val/dev/test (R88)."""
    if not labels:
        return {"enabled": False, "reason": "no reference labels supplied"}
    by_class = set(classes)
    display_to_code = {str(v): str(k) for k, v in (display or {}).items()}
    true, pred, proba, groups = [], [], [], []
    unit_ids = {row["unit"].unit_id for row in units}
    matched = unknown = 0
    # labels that name no unit in this input + units without any label
    unmatched = sum(1 for key in labels if key not in unit_ids)
    for row in units:
        uid = row["unit"].unit_id
        if uid not in labels:
            unmatched += 1
            continue
        label = str(labels[uid])
        if label not in by_class:
            label = display_to_code.get(label, label)
        if label not in by_class:
            unknown += 1
            continue
        matched += 1
        true.append(label)
        pred.append(row["predicted"])
        proba.append(row["proba"])
        groups.append(row["unit"].subject)
    result = {
        "enabled": True,
        "role": "reference",
        "labels_source": labels_source,
        "n_labelled_units": len(labels),
        "n_matched": matched,
        "n_unmatched": unmatched,
        "n_unknown_class": unknown,
        "note": "reference metrics from user-provided labels; not used for model selection",
    }
    if matched == 0:
        result["metrics"] = None
        return result
    metrics = compute_metrics(np.asarray(true), np.asarray(pred), np.vstack(proba),
                              classes, np.asarray(groups), seed=seed, unit=unit,
                              n_boot=int(n_boot))
    result["metrics"] = metrics
    return result




_TUEV_DROP = ['PHOTIC-REF', 'IBI', 'BURSTS', 'SUPPR', 'EEG ROC-REF', 'EEG LOC-REF',
              'EEG EKG1-REF', 'EMG-REF', 'EEG C3P-REF', 'EEG C4P-REF', 'EEG SP1-REF',
              'EEG SP2-REF', 'EEG LUC-REF', 'EEG RLC-REF', 'EEG RESP1-REF',
              'EEG RESP2-REF', 'EEG EKG-REF', 'RESP ABDOMEN-REF', 'ECG EKG-REF',
              'PULSE RATE', 'EEG PG2-REF', 'EEG PG1-REF']
_TUEV_DROP += [f'EEG {i}-REF' for i in range(20, 129)]


def _norm_channel(name) -> str:
    value = str(name).strip().upper()
    if value.startswith("EEG "):
        value = value[4:]
    if value.endswith("-REF"):
        value = value[:-4]
    return "".join(value.split())


def _read_tuev_event_channels(edf_path, input_names, n_windows: int,
                              window_s: float | None, step_s: float | None,
                              derive) -> np.ndarray | None:
    """Map each uniform window to the offending channel from the TUEV ``.rec``.

    The research cache is event-centred; ``apply_path`` slides a uniform grid, so
    each window uses the event whose interval centre is closest to the window
    centre.  Missing/short ``.rec`` returns ``None`` (caller keeps the feature
    default 0 and records a warning) instead of failing the whole batch.
    """
    rec_path = Path(str(edf_path)[:-4] + ".rec") if str(edf_path).lower().endswith(".edf") else Path(edf_path).with_suffix(".rec")
    if not rec_path.exists():
        return None
    try:
        ev = np.atleast_2d(np.genfromtxt(rec_path, delimiter=","))
    except Exception:  # noqa: BLE001
        return None
    if ev.size == 0 or ev.ndim != 2 or ev.shape[1] < 3:
        return None
    try:
        import mne

        raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose="ERROR")
        # ``.rec`` column 1 indexes the original EDF channel table (0-based),
        # so keep the names *before* dropping non-EEG channels.
        original = list(raw.ch_names)
        drop = [c for c in _TUEV_DROP if c in raw.ch_names]
        if drop:
            raw.drop_channels(drop)
        raw.close()
    except Exception:  # noqa: BLE001
        original = list(input_names or [])
    pairs = [(_norm_channel(a), _norm_channel(b)) for a, b in (derive or [])]
    if not pairs:
        pairs = [("FP1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"),
                 ("FP2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2"),
                 ("FP1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
                 ("FP2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2")]

    def pair_of(idx: int) -> int:
        try:
            key = _norm_channel(original[int(idx)])
        except Exception:  # noqa: BLE001
            return 0
        for k, (a, b) in enumerate(pairs):
            if key in (a, b):
                return k
        return 0

    channels = np.asarray([pair_of(row[0]) for row in ev], dtype=int)
    starts, ends = ev[:, 1].astype(float), ev[:, 2].astype(float)
    centres = (starts + ends) / 2.0
    out = np.zeros(int(n_windows), dtype=int)
    win = float(window_s or 0.0)
    hop = float(step_s or window_s or 0.0)
    for i in range(int(n_windows)):
        center = i * hop + win / 2.0
        j = int(np.argmin(np.abs(centres - center)))
        out[i] = int(channels[j])
    return out


def apply_path(
    asset_path: str | Path,
    input_path: str | Path,
    out_dir: str | Path,
    mode: str = "batch",
    unit_id: str | None = None,
    window_index: int | None = None,
    *,
    labels=None,
    labels_path: str | Path | None = None,
    seed: int = 0,
    n_boot: int = 2000,
    progress=None,
) -> dict:
    if mode not in ("batch", "single", "segment"):
        raise AsaError("F-270", f"unsupported apply mode: {mode}")
    asset = load_asset(asset_path)
    pp = PreprocessSpec.from_dict((asset.raw.get("preprocessing") or {}).get("spec"))
    declared_feature = any(
        t.get("kind") == "feature" and str(t.get("id")) == str(asset.features)
        for t in ((asset.raw.get("method") or {}).get("tools") or [])
    )
    if (not asset.features or not isinstance(asset.features, str)
            or (asset.features not in FEATURES and not declared_feature)):
        raise AsaError("F-272", f"unsupported feature set: {asset.features}")
    if asset.features not in FEATURES:
        try:
            resolve_asset_feature(asset.path.parent, asset.features)
        except ValueError as exc:
            message = str(exc)
            code = "F-002" if "sha256 mismatch" in message else "F-273"
            reason = "HASH_MISMATCH" if code == "F-002" else "ASSET_INVALID"
            raise AsaError(code, message, {"reason": reason}) from exc
    feature_scope = str(((asset.raw.get("method") or {}).get("feature_scope")) or "unit")
    if feature_scope == "batch" and mode != "batch":
        raise AsaError("F-271", "this asset requires batch input (batch feature statistics)",
                       {"reason": "BATCH_REQUIRED", "kind": "feature_scope",
                        "feature_scope": feature_scope})
    if (asset.requires_batch or adaptation_requires_batch(asset.adaptation)) and mode != "batch":
        raise AsaError("F-271", "this asset requires batch input (subject adaptation)",
                       {"reason": "BATCH_REQUIRED", "kind": asset.adaptation.get("kind")})

    dataset = read_dataset(input_path)
    compat = asset.raw.get("compat") or {}
    input_kind = str(compat.get("input") or
                     ("feature_array" if asset.features == "precomputed" else "raw_eeg"))
    if input_kind == "feature_array" and dataset.source_format not in ("array_npz", "array_npy"):
        raise AsaError(
            "F-272",
            "this asset only accepts precomputed feature arrays "
            f"X (n_units, 1, {asset.feature_dim}); raw EEG/EDF inputs are not supported",
            {"reason": "INPUT_INCOMPATIBLE", "input": "feature_array",
             "accepted": ["array_npz", "array_npy"], "got": dataset.source_format,
             "feature_dim": asset.feature_dim})
    if input_kind == "preprocessed" and dataset.source_format != "preprocessed":
        raise AsaError(
            "F-272",
            "this asset was built from a preprocessed three-piece bundle; apply it "
            "to a preprocessed bundle (or use the raw-data build path for raw EDF)",
            {"reason": "INPUT_INCOMPATIBLE", "input": "preprocessed",
             "accepted": ["preprocessed"], "got": dataset.source_format})
    feature_source = ("builtin" if asset.features in FEATURES
                      else f"asset:{asset.features}")
    expected_channels = list(compat.get("channels") or [])
    if expected_channels and not pp.derive and dataset.source_format in ("raw", "eeglab", "bids"):
        from .channels import restrict_to_channels
        restrict_to_channels(dataset.units, expected_channels)
        dataset.channels = expected_channels
    units = dataset.units
    if not units:
        raise AsaError("F-272", f"no units found in {input_path}")
    if mode in ("single", "segment"):
        if unit_id:
            units = [u for u in units if u.unit_id == unit_id]
            if not units:
                raise AsaError("F-272", f"unit_id not found: {unit_id}")
        else:
            units = units[:1]

    if str((asset.adaptation or {}).get("scope")) == "per_subject_session":
        missing = [u.unit_id for u in units if not (u.meta or {}).get("session")]
        if missing:
            raise AsaError(
                "F-271",
                "per_subject_session adaptation requires a 'sessions' array in the "
                "feature-array input (one session id per row)",
                {"reason": "SESSION_REQUIRED", "n_missing": len(missing),
                 "example": missing[:3]},
            )

    total_units = len(units)
    processed_units = 0

    def _progress_unit(unit_id=None):
        nonlocal processed_units
        processed_units += 1
        if progress is not None:
            try:
                progress(processed_units, total_units, unit_id)
            except Exception:  # noqa: BLE001 - progress must never break apply
                pass

    if progress is not None:
        try:
            progress(0, total_units, None)
        except Exception:  # noqa: BLE001
            pass
    sfreq = dataset.sfreq or asset.sampling_rate_hz
    window_s = asset.window_s
    step_s = asset.step_s
    model = joblib.load(asset.model_path)
    classes = [str(c) for c in model.classes_]
    display = {str(k): str(v) for k, v in asset.labels.items()}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = _read_reference_labels(labels, labels_path)
    labels_source = str(labels_path) if labels_path else (None if not labels else "mapping")

    # R54: in batch mode a broken file is skipped and reported; every file
    # failing still produces a report (and then fails the job).
    feature_params = dict(asset.raw.get("method", {}).get("feature_params") or {})
    event_source = feature_params.pop("event_source", None)
    warnings: list[dict] = []
    blocks, units_ok, subjects, errors = [], [], [], []
    adapt_scope = str((asset.adaptation or {}).get("scope", "per_subject"))
    adapt_subjects: list[str] = []
    for unit in units:
        try:
            # Same shared order as core.build: native continuous preprocess ->
            # windows; array/preprocessed legacy passthrough path.
            windows, sfreq, _names = load_windows_for_unit(
                unit, pp, default_sfreq=sfreq, source_format=dataset.source_format,
                fallback_channels=dataset.channels)
            if mode == "segment":
                if window_index is None:
                    raise AsaError("F-272", "segment mode requires window_index")
                if not (0 <= window_index < len(windows)):
                    raise AsaError("F-272", f"window_index out of range: {window_index}")
                windows = windows[window_index:window_index + 1]
            params = dict(feature_params)
            if event_source == "rec_sidecar":
                ev = _read_tuev_event_channels(unit.path, _names, len(windows),
                                               window_s, step_s, pp.derive)
                if ev is None:
                    warnings.append({
                        "unit_id": unit.unit_id,
                        "code": "TUEV_REC_MISSING",
                        "message": (".rec sidecar not found/readable; event_channels "
                                    "defaults to 0 (feature dim/apply still valid)"),
                    })
                else:
                    params["event_channels"] = ev
            F = extract_features(windows, sfreq, asset.features, params,
                                 asset_dir=asset.path.parent)
            if asset.feature_dim and F.shape[1] != asset.feature_dim:
                raise AsaError("F-272",
                               f"feature dim mismatch: asset={asset.feature_dim}, got={F.shape[1]}")
        except Exception as exc:  # noqa: BLE001
            if mode != "batch":
                raise
            errors.append({"unit_id": unit.unit_id,
                           "code": getattr(exc, "code", None),
                           "error": getattr(exc, "message", str(exc))})
            _progress_unit(unit.unit_id)
            continue
        blocks.append(F)
        units_ok.append(unit)
        subjects.extend([unit.subject] * len(F))
        adapt_subjects.extend([_adaptation_group(unit, adapt_scope)] * len(F))
        _progress_unit(unit.unit_id)

    common = {
        "schema": "asa.apply/v1",
        "mode": mode,
        "asset": {"id": asset.asset_id, "version": asset.version,
                  "sha256": _sha256(asset.path), "asset_class": asset.asset_class},
        "model_sha256": asset.model_sha256,
        "input": {"path": str(input_path),
                  "sha256": _sha256(Path(input_path)) if Path(input_path).is_file() else None,
                  "source_format": dataset.source_format, "sfreq": sfreq},
        "n_units_requested": len(units),
        "n_ok": len(units_ok),
        "n_errors": len(errors),
        "errors": errors,
        "warnings": warnings,
        "classes": classes,
        "feature": {"name": asset.features, "scope": feature_scope,
                    "source": feature_source},
    }
    if not blocks:
        report = {**common, "status": "failed", "n_units": 0, "n_windows": 0,
                  "adaptation": {"kind": asset.adaptation.get("kind", "none"),
                                 "applied": False},
                  "predictions": None, "unit_predictions": None,
                  "distribution": {}, "window_distribution": {},
                  "external_evaluation": {"enabled": False, "reason": "no units succeeded"}}
        report = _json_safe(report)
        report_path = write_json_atomic(out_dir / "report.json", report)
        raise AsaError("F-270", f"apply produced no predictions: {errors[:3]}",
                       {"reason": "APPLY_FAILED", "report": str(report_path),
                        "n_errors": len(errors), "errors": errors[:5]})

    F = np.concatenate(blocks, axis=0)
    reference = None
    if str(asset.adaptation.get("kind", "none")) in ("coral", "self_training"):
        reference = load_adaptation_reference(asset.adaptation.get("reference"), asset.path.parent)
    proba, classes, adapt_info = adapt_and_predict(
        F, np.asarray(adapt_subjects or subjects), asset.adaptation, model,
        reference=reference,
    )
    rows = [(unit, list(range(len(block)))) for unit, block in zip(units_ok, blocks)]

    units_out = _unit_aggregate(rows, proba, classes)
    unit_rows = [{
        "unit_id": str(row["unit"].unit_id),
        "subject": str(row["unit"].subject),
        "n_windows": int(row["n_windows"]),
        "predicted": display.get(str(row["predicted"]), str(row["predicted"])),
        "predicted_code": str(row["predicted"]),
        "confidence": float(row["confidence"]),
        "reference_label": str(labels.get(row["unit"].unit_id, "") or ""),
        "probabilities": {str(c): float(p) for c, p in zip(classes, row["proba"])},
    } for row in units_out]
    pred_path = out_dir / "predictions.csv"
    with pred_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["unit_id", "subject", "window", "predicted", "predicted_code",
                  "confidence"] + [f"prob_{c}" for c in classes]
        w.writerow(header)
        offset = 0
        for unit, indices in rows:
            for j in indices:
                code = classes[int(proba[offset + j].argmax())]
                w.writerow([unit.unit_id, unit.subject, j, display.get(code, code), code,
                            float(proba[offset + j].max())]
                           + [float(p) for p in proba[offset + j]])
            offset += len(indices)

    unit_path = out_dir / "unit_predictions.csv"
    with unit_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["unit_id", "subject", "n_windows", "predicted", "predicted_code",
                    "confidence", "reference_label"]
                   + [f"prob_{c}" for c in classes])
        for row in units_out:
            unit = row["unit"]
            code = row["predicted"]
            w.writerow([unit.unit_id, unit.subject, row["n_windows"],
                        display.get(code, code), code, row["confidence"],
                        labels.get(unit.unit_id, "")] + [float(p) for p in row["proba"]])

    reference_eval = _external_evaluation(units_out, classes, labels, labels_source,
                                          display=display, seed=seed, unit=asset.unit,
                                          n_boot=n_boot)
    report = {
        **common,
        "status": "ok" if not errors else "partial",
        "n_units": len(units_ok),
        "n_windows": int(F.shape[0]),
        "classes": classes,
        "label_names": display,
        "adaptation": adapt_info,
        "predictions": str(pred_path),
        "unit_predictions": str(unit_path),
        "distribution": {c: int(sum(1 for r in units_out if r["predicted"] == c)) for c in classes},
        "window_distribution": {c: int((np.asarray(classes)[proba.argmax(axis=1)] == c).sum())
                                for c in classes},
        "external_evaluation": reference_eval,
        "units": unit_rows,
    }
    report = _json_safe(report)
    write_json_atomic(out_dir / "report.json", report)
    return report


def apply_npz(asset_path, input_path, out_dir):
    return apply_path(asset_path, input_path, out_dir, mode="batch")
