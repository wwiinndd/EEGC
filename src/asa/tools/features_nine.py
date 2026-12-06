"""Nine-task feature extractors: TUAB 128-d and TUSL 40-d.

These extractors live in their own module because the B-scheme assets feed the
*raw* EEG path (``PreprocessSpec.channels`` / ``derive`` -> windows -> features ->
classifier).  They are intentionally **not** registered in
:data:`asa.tools.features.FEATURES` yet; registration is a later task (t11).

Both functions take ``X (n_windows, n_channels, n_times)`` and a sampling rate,
and return a 2-D ``(n_windows, dim)`` float array.

- ``tuab128``: 16-channel montage.  The four blocks build the exact formulas
  used by the reference caches: Welch PSD (``nperseg=1 s``, 50 % overlap),
  band-power sum -> log10, 90 % spectral edge, log-log slope over all PSD
  frequencies, and log total power.  Block sizes: 80 + 16 + 16 + 16 = 128.
  This differs deliberately from the generic helpers in ``tools/features.py``
  (Hanning FFT, band *mean*, 95 % edge, 1-40 Hz slope) because the cached
  reference features must be reproduced exactly.
- ``tusl40``: 8 derived bipolar channels x 5 bands = 40.  Band power follows
  the TUSL preprocessing pipeline: Welch PSD (``nperseg=min(512, n_times)``,
  50 % overlap), mean PSD per band, log10.  Output order is channel-major
  (ch0 bands 0..4, ch1 bands 0..4, ...),
  matching ``tools/features.py::bandpower5``.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

TUAB_CHANNELS = 16
TUSL_CHANNELS = 8


def _check_windows(X: np.ndarray, *, channels: int, name: str) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3:
        raise ValueError(f"{name} expects X (n, channels, n_times); got shape {X.shape}")
    if X.shape[1] != channels:
        raise ValueError(
            f"{name} expects {channels} channels; got {X.shape[1]} (shape {X.shape})"
        )
    if X.shape[2] < 8:
        raise ValueError(f"{name} needs at least 8 time samples; got {X.shape[2]}")
    return X


def _psd(X: np.ndarray, sfreq: float, nperseg: int, noverlap: int):
    return welch(X, fs=float(sfreq), nperseg=int(nperseg),
                 noverlap=int(noverlap), axis=-1)


def _band_power(pxx: np.ndarray, freqs: np.ndarray, *, agg: str,
                floor: float) -> np.ndarray:
    """(n, C, F) PSD -> (n, C, n_bands) log10 band power (sum or mean)."""
    from .features import BANDS  # lazy: avoids a circular import at registration

    values = []
    for lo, hi in BANDS.values():
        mask = (freqs >= lo) & (freqs < hi)
        if not mask.any():
            raise ValueError(f"no PSD bins in band [{lo}, {hi})")
        block = pxx[..., mask]
        values.append(block.sum(axis=-1) if agg == "sum" else block.mean(axis=-1))
    stacked = np.stack(values, axis=-1)
    return np.log10(np.maximum(stacked, floor))


def tuab128(X: np.ndarray, sfreq: float, **_) -> np.ndarray:
    """TUAB 128-d: bp80 + spectral-edge16 + slope16 + total-power16."""
    X = _check_windows(X, channels=TUAB_CHANNELS, name="tuab128")
    n, c, t = X.shape
    nperseg = max(8, min(int(round(float(sfreq))), t))
    freqs, pxx = _psd(X, sfreq, nperseg=nperseg, noverlap=nperseg // 2)

    bp = _band_power(pxx, freqs, agg="sum", floor=1e-20).reshape(n, -1)

    cumulative = np.cumsum(pxx, axis=-1)
    threshold = 0.9 * cumulative[..., -1:]
    edge_idx = np.argmax(cumulative >= threshold, axis=-1)
    edge = np.asarray(freqs, dtype=np.float64)[edge_idx]

    lf = np.log10(np.maximum(freqs, 1e-6))
    lp = np.log10(np.maximum(pxx, 1e-20)).transpose(0, 2, 1).reshape(-1, len(freqs))
    slope = np.polyfit(lf, lp.T, 1)[0].reshape(n, c)

    total = np.log10(np.maximum(pxx.sum(axis=-1), 1e-20))

    return np.concatenate([
        bp,
        np.nan_to_num(edge),
        np.nan_to_num(slope),
        np.nan_to_num(total),
    ], axis=1)


def tusl40(X: np.ndarray, sfreq: float, **_) -> np.ndarray:
    """TUSL 40-d: 8 bipolar channels x 5 log band powers (channel-major)."""
    X = _check_windows(X, channels=TUSL_CHANNELS, name="tusl40")
    n, c, t = X.shape
    nperseg = max(8, min(512, t))
    freqs, pxx = _psd(X, sfreq, nperseg=nperseg, noverlap=nperseg // 2)
    from .features import BANDS

    bp = _band_power(pxx, freqs, agg="mean", floor=1e-20)  # (n, c, 5)
    return np.nan_to_num(bp.reshape(n, c * len(BANDS)))
