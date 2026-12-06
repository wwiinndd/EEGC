"""One preprocessing order for both build and apply (t14).

Native inputs (raw EDF/BDF, EEGLAB SET, BIDS) are decoded as a **continuous**
``(n_channels, n_times)`` signal, preprocessed as a whole (channel select /
bipolar derive -> band-pass/notch -> resample), and only then sliced into
``window_s`` / ``step_s`` windows.  This matches the research pipeline and
removes the window-edge filter transients of the old "window first, filter
each window" order.

Array (``array_npz``/``array_npy``) and preprocessed-bundle inputs already
arrive as windows; they pass through without band-pass/notch/resampling.
Arrays may still carry an explicit channel plan (select/derive only);
preprocessed bundles may not.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..tools.preprocess import PreprocessSpec, apply_preprocessing, window_signal
from .errors import AsaError
from .readers import Unit, load_unit_signal, load_unit_windows

NATIVE_FORMATS = ("raw", "eeglab", "bids")


def load_windows_for_unit(
    unit: Unit,
    spec: PreprocessSpec | None,
    *,
    default_sfreq: float | None,
    source_format: str,
    fallback_channels: list[str] | None = None,
) -> tuple[np.ndarray, float | None, list[str] | None]:
    """Return ``(windows, output_sfreq, input_channel_names)`` for one unit.

    ``windows`` is ``(n_windows, n_channels, n_times)``.  Native inputs run
    preprocessing on the continuous signal before windowing; array/preprocessed
    inputs pass through (arrays may apply select/derive only).
    """
    spec = spec or PreprocessSpec()
    if source_format in NATIVE_FORMATS:
        data, native_sfreq, names = load_unit_signal(unit)
        picks = (unit.meta or {}).get("pick_channels")
        if picks:
            from .channels import select_channel_indices
            indices = select_channel_indices(names, picks)
            data = data[indices]
            names = [names[i] for i in indices]
        prepped, sfreq = apply_preprocessing(data[None, ...], native_sfreq, spec,
                                             channel_names=names)
        windows = window_signal(prepped[0], sfreq, spec.window_s, spec.step_s)
        return windows, float(sfreq), names

    want_channels = bool(spec.channels or spec.derive)
    # Arrays and preprocessed bundles are already windowed: do not band-pass,
    # notch or resample them again.  Arrays may still carry an explicit
    # channel plan (they need channel names for selection/derivation).
    load_sfreq = None if want_channels else default_sfreq
    loaded = load_unit_windows(unit, load_sfreq, spec.window_s, spec.step_s,
                               return_channel_names=want_channels)
    if want_channels:
        windows, names = loaded
        names = names or fallback_channels
    else:
        windows, names = loaded, None
    prep_sfreq = unit.meta.get("sfreq") or default_sfreq
    if source_format == "preprocessed":
        if want_channels:
            raise AsaError("F-272",
                           "channels/derive are not applicable to preprocessed inputs",
                           {"reason": "INPUT_INCOMPATIBLE"})
        return windows, (float(prep_sfreq) if prep_sfreq is not None else None), names
    if want_channels:
        # selection/derive only; no signal filtering/resampling for arrays
        plan = replace(spec, bandpass=None, notch=None, resample_hz=None)
        windows, _ = apply_preprocessing(windows, prep_sfreq, plan,
                                         channel_names=names)
    return windows, (float(prep_sfreq) if prep_sfreq is not None else None), names
