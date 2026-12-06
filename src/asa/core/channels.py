"""Channel alignment for heterogeneous raw recordings (R-201, 2026-12-02).

Real EEG corpora routinely mix montages: one TUAB folder can contain EDFs with
36, 30 and 31 channels.  The build stage pools per-unit windows with
``np.concatenate(axis=0)``, which requires identical ``(channels, samples)``
and used to fail with an opaque numpy error (or, worse, silently mix channel
orders when the counts happened to match).

This module normalizes channel names, takes the intersection across units and
records the per-unit pick list in ``Unit.meta``.  Alignment happens at **read
time**, before the split plan is created, so no split ever references a unit
that later disappears. ``load_unit_windows()`` applies the pick list while
loading signals.

Channel-name normalization is deliberately conservative: it only strips an
``EEG`` prefix, separators, and common reference suffixes, so ``EEG FP1-REF``
maps to ``FP1`` while ``FP1``/``FP2`` stay distinct.
"""
from __future__ import annotations

import re

import numpy as np
from collections import Counter

from .errors import AsaError

SCHEMA_ALIGNMENT = "asa.channel_alignment/v1"


def channel_key(name: str) -> str:
    """Canonical comparison key for a channel name."""
    raw = str(name or "").strip()
    if not raw:
        return ""
    text = raw.upper()
    text = re.sub(r"^EEG[\s_\-]*", "", text)
    text = re.sub(r"[\s_\-]+", "", text)
    text = re.sub(r"(REF|LE|AVG|M1|M2)$", "", text)
    return text


def _read_channel_names(path) -> list[str]:
    """Read only the header (no data preload) and return EEG channel names."""
    import mne

    suffix = path.suffix.lower()
    if suffix in (".edf", ".bdf"):
        raw = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    elif suffix == ".set":
        raw = mne.io.read_raw_eeglab(path, preload=False, verbose="ERROR")
    else:
        raise AsaError("F-030", f"unsupported raw format for channel scan: {path}",
                       {"reason": "UNSUPPORTED_FORMAT"})
    try:
        raw.pick("eeg")
    except Exception:  # noqa: BLE001 - some EDFs carry no EEG-typed channels
        pass
    return [str(name) for name in raw.ch_names]


def align_raw_units(units) -> dict | None:
    """Align raw/eeglab units to their common channels (in place).

    Returns an alignment record, or ``None`` when there is nothing to align.
    Raises ``F-211`` when the recordings share no channel at all.
    """
    units = list(units or [])
    if not units:
        return None
    mappings: list[dict[str, str]] = []
    orders: list[list[str]] = []
    aligned_units = []
    original_counts: Counter[int] = Counter()
    warnings: list[str] = []
    for unit in units:
        try:
            names = _read_channel_names(unit.path)
        except Exception as exc:  # noqa: BLE001 - keep the unit for per-unit errors
            # Apply/preprocessing can still report a per-unit failure later; a
            # corrupt header must not abort the whole read (partial apply).
            warnings.append(f"{unit.unit_id}: cannot read channel header ({exc})")
            continue
        if not names:
            raise AsaError("F-030", f"no EEG channels in {unit.path}",
                           {"reason": "NO_EEG_CHANNELS", "unit_id": unit.unit_id})
        original_counts[len(names)] += 1
        mapping: dict[str, str] = {}
        order: list[str] = []
        for name in names:
            key = channel_key(name)
            if not key:
                continue
            if key not in mapping:
                mapping[key] = name
                order.append(key)
            elif mapping[key] != name:
                warnings.append(
                    f"{unit.unit_id}: channels {mapping[key]!r} and {name!r} "
                    f"share the key {key!r}; keeping {mapping[key]!r}")
        mappings.append(mapping)
        orders.append(order)
        aligned_units.append(unit)

    if not aligned_units:
        # Keep per-unit failure semantics (apply reports F-270; build reports
        # the specific unit error) instead of aborting the whole read.
        return {"schema": SCHEMA_ALIGNMENT, "n_channels": None, "raw_counts": {},
                "common_channels": [], "channel_keys": [], "dropped": {},
                "n_units_aligned": 0, "warnings": warnings}
    common = set(mappings[0])
    for mapping in mappings[1:]:
        common &= set(mapping)
    if not common:
        sample = {u.unit_id: list(m.keys())[:8] for u, m in zip(units[:5], mappings[:5])}
        raise AsaError(
            "F-211",
            "no common EEG channel across recordings; check channel names/montage "
            "or normalize the channel labels before building",
            {"reason": "CHANNEL_INCONSISTENT", "sample_channels": sample,
             "n_units": len(units)})

    # Keep the first unit's (clinical) channel order, restricted to the common set.
    order = [key for key in orders[0] if key in common]
    for unit, mapping in zip(aligned_units, mappings):
        picks = [mapping[key] for key in order]
        unit.meta["channel_map"] = dict(mapping)
        unit.meta["pick_channels"] = picks
        unit.meta["channel_keys"] = list(order)
        unit.meta["n_channels"] = len(picks)

    dropped = {}
    for unit, mapping in zip(aligned_units, mappings):
        extra = len(mapping) - len(order)
        if extra:
            dropped[unit.unit_id] = extra
    alignment = {
        "schema": SCHEMA_ALIGNMENT,
        "n_channels": len(order),
        "raw_counts": {str(k): v for k, v in sorted(original_counts.items())},
        "common_channels": [mappings[0][key] for key in order],
        "channel_keys": list(order),
        "dropped": dropped,
        "n_units_aligned": len(aligned_units),
        "warnings": warnings,
    }
    return alignment


def restrict_to_channels(units, expected_channels) -> list[str]:
    """Re-point raw units at an asset's channel list (apply-time compatibility).

    The asset stores the channels it was trained on; a new recording may carry
    extra channels (or a different order).  Missing channels are an explicit
    ``F-272`` instead of a silent feature-dimension mismatch.
    """
    expected = [str(name) for name in (expected_channels or [])]
    keys = [channel_key(name) for name in expected]
    for unit in units:
        mapping = unit.meta.get("channel_map")
        if not mapping:
            continue  # array/preprocessed units cannot be re-aligned by name
        missing = [name for name, key in zip(expected, keys) if key not in mapping]
        if missing:
            raise AsaError(
                "F-272",
                f"input {unit.unit_id} is missing channels required by the asset: "
                f"{missing[:8]}",
                {"reason": "INPUT_INCOMPATIBLE", "missing_channels": missing,
                 "unit_id": unit.unit_id})
        picks = [mapping[key] for key in keys]
        unit.meta["pick_channels"] = picks
        unit.meta["channel_keys"] = list(keys)
        unit.meta["n_channels"] = len(picks)
    return expected


def select_channel_indices(actual_names, requested) -> list[int]:
    """Indices of ``requested`` channels (normalized match) in ``actual_names``."""
    keyed = {}
    for idx, name in enumerate(actual_names):
        keyed.setdefault(channel_key(name), idx)
    indices = []
    missing = []
    for name in requested or []:
        idx = keyed.get(channel_key(name))
        if idx is None:
            missing.append(name)
        else:
            indices.append(idx)
    if missing:
        raise AsaError(
            "F-272",
            f"input is missing channels required by the asset: {missing[:8]}",
            {"reason": "INPUT_INCOMPATIBLE", "missing_channels": missing})
    return indices


def derive_channels(data, actual_names, derive):
    """Build bipolar derivations ``[A, B] -> A-B`` from a (C, T)/(n, C, T) array.

    Returns ``(derived_data, derived_names)`` in ``derive`` order.
    """
    was_3d = getattr(data, "ndim", 0) == 3
    array = data if was_3d else data[None, ...]
    indices = {}
    for idx, name in enumerate(actual_names):
        indices.setdefault(channel_key(name), idx)
    rows = []
    names = []
    missing = []
    for pair in derive or []:
        if len(pair) != 2:
            raise AsaError("F-273", f"invalid derive pair: {pair!r}",
                           {"reason": "ASSET_INVALID", "pair": pair})
        a, b = channel_key(pair[0]), channel_key(pair[1])
        ia, ib = indices.get(a), indices.get(b)
        if ia is None or ib is None:
            missing.extend([name for name, idx in ((pair[0], ia), (pair[1], ib)) if idx is None])
            continue
        rows.append(array[:, ia, :] - array[:, ib, :])
        names.append(f"{pair[0]}-{pair[1]}")
    if missing:
        raise AsaError(
            "F-272",
            f"cannot derive bipolar channels; missing source channels: {sorted(set(missing))[:8]}",
            {"reason": "INPUT_INCOMPATIBLE", "missing_channels": sorted(set(missing))})
    if not rows:
        raise AsaError("F-273", "derive list produced no channels",
                       {"reason": "ASSET_INVALID"})
    stacked = np.stack(rows, axis=1)
    return (stacked if was_3d else stacked[0]), names
