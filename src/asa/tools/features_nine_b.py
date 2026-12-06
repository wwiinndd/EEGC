"""B-plan feature ports for the nine tasks: TUEV 390-d and HMC 180-d (t9).

This module is a *port* of the research feature definitions into the v2
``feature_fn(X, sfreq, **params) -> (n, dim)`` convention.  It is deliberately
self-contained: nothing here is registered in ``tools/features.py`` yet (the
task keeps B-plan ports separate from the default feature registry), and no
GPU / deep-learning module is imported.

Two functions:

``tuev390(X, sfreq, event_channels=None)``
    16 bipolar TUEV channels, 5 s windows at 200 Hz -> 390 features:
    morphology 224-d (``tools/tuev_morph5s.py::morph_block``) concatenated with
    morph2 166-d (``tools/tuev_morph2.py::process_one`` feature block): 5 bands
    x 16 channels x (line length, log energy) = 160, cross-channel correlation
    mean/std = 2, offending-event-channel features = 4.

``hmc180(X, sfreq, subjects=None, epochs=None)``
    4 EEG channels, 30 s epochs -> 180 features from
    ``tools/hmc_test_oneshot.py``: 24-d band/total power block + 12-d ratios
    (theta/alpha, alpha/beta, (delta+theta)/(alpha+beta)) + 6 neighbours
    (+/-1, +/-2, +/-3 epochs) x 24-d = 180.  Context neighbours are looked up by
    ``(subject, epoch)``; missing neighbours fall back to the current epoch,
    exactly like the research code.

Research reference and parity evidence: ``tests/test_features_nine_b.py`` and
``docs/evidence/features-nine-b/README.md``.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt, welch

TUEV_FS = 200.0
TUEV_N_TIMES = 1000  # 5 s @ 200 Hz
TUEV_N_CHANNELS = 16
TUEV_REGIONS = {"full": (0, 1000), "center": (450, 650)}
TUEV_BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]

HMC_FS = 256.0
HMC_EPOCH_S = 30.0
HMC_N_CHANNELS = 4
#: (delta, theta, alpha, sigma, beta) — note alpha/sigma overlap, as in
#: ``tools/hmc_rf.py::BANDS`` (12-15 Hz sigma) and ``hmc_test_oneshot.py``.
HMC_BANDS = [(0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (12.0, 15.0), (15.0, 30.0)]
HMC_CONTEXT = (-3, -2, -1, 1, 2, 3)


def _as_windows(X, *, name: str) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim != 3:
        raise ValueError(f"{name} expects X (n_windows, n_channels, n_times); got {X.shape}")
    if not np.issubdtype(X.dtype, np.number):
        raise ValueError(f"{name} expects a numeric X; got dtype {X.dtype}")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} expects finite X (no NaN/Inf)")
    if len(X) == 0:
        raise ValueError(f"{name} expects at least one window; got X{X.shape}")
    return X


def _morph224(w: np.ndarray) -> np.ndarray:
    """224-d morphology block, copied from ``tools/tuev_morph5s.py:50-71``.

    ``w`` is ``(n, 16, 1000)`` (float32 in the research cache); the two regions
    are the full 5 s window and its central 1 s (450:650).
    """
    single = w.ndim == 2
    if single:
        w = w[None]
    outs = []
    for _name, (a, b) in TUEV_REGIONS.items():
        seg = w[:, :, a:b]
        d = np.diff(seg, axis=-1)
        var = seg.var(axis=-1) + 1e-12
        activity = np.log10(var)
        mobility = np.sqrt(d.var(axis=-1) / var)
        dd = np.diff(seg, n=2, axis=-1)
        complexity = np.sqrt(np.abs(dd).var(axis=-1) / (d.var(axis=-1) + 1e-12)) / (mobility + 1e-12)
        line = np.abs(d).mean(axis=-1)
        zcr = (np.abs(np.diff(np.signbit(seg), axis=-1))).mean(axis=-1)
        p2p = np.log10(seg.max(axis=-1) - seg.min(axis=-1) + 1e-12)
        z = (seg - seg.mean(axis=-1, keepdims=True)) / (seg.std(axis=-1, keepdims=True) + 1e-12)
        kurt = (z ** 4).mean(axis=-1)
        outs.append(np.stack([activity, mobility, complexity, line, zcr, p2p, kurt], axis=-1))
    feats = np.concatenate([o.reshape(len(w), -1) for o in outs], axis=1)
    return feats[0] if single else feats


def _morph2_166(w: np.ndarray, event_channels: np.ndarray) -> np.ndarray:
    """166-d morph2 block, copied from ``tools/tuev_morph2.py:123-154``.

    ``w`` is ``(n, 16, 1000)`` at 200 Hz.  The research code filters the whole
    continuous recording before cutting windows; here the supplied 5 s window is
    filtered (this is the only possible behaviour for a window-only API; it is
    recorded as a known edge-effect difference in the evidence README).
    """
    n = len(w)
    cols = []
    for lo, hi in TUEV_BANDS:
        sos = butter(4, [lo, hi], btype="bandpass", fs=TUEV_FS, output="sos")
        fb = sosfiltfilt(sos, w, axis=-1).astype(np.float32)
        c = fb[:, :, 450:650]
        ll = np.abs(np.diff(c, axis=-1)).mean(axis=-1)          # (n, 16)
        en = np.log10((c ** 2).mean(axis=-1) + 1e-12)           # (n, 16)
        cols.append(np.concatenate([ll, en], axis=1))
    flat = w.reshape(n, TUEV_N_CHANNELS, -1)
    z = (flat - flat.mean(axis=-1, keepdims=True)) / (flat.std(axis=-1, keepdims=True) + 1e-9)
    corr = np.einsum("nct,ndt->ncd", z, z) / z.shape[-1]
    iu = np.triu_indices(TUEV_N_CHANNELS, 1)
    cc = corr[:, iu[0], iu[1]]
    sync = np.stack([cc.mean(axis=1), cc.std(axis=1)], axis=1)
    ev_f = np.empty((n, 4), dtype=np.float32)
    for j in range(n):
        k = int(event_channels[j])
        seg_c = w[j, k, 450:650]
        seg_f = w[j, k]
        ev_f[j] = [np.log10(seg_c.var() + 1e-12),
                   np.abs(np.diff(seg_c)).mean(),
                   ((seg_c - seg_c.mean()) ** 4).mean() / (seg_c.var() ** 2 + 1e-12),
                   np.abs(np.diff(seg_f)).mean()]
    return np.concatenate([*cols, sync, ev_f], axis=1)[:, :166]


def tuev390(X: np.ndarray, sfreq: float, **params) -> np.ndarray:
    """TUEV 390-d = morphology 224-d ⊕ morph2 166-d.

    Parameters
    ----------
    X : (n_windows, 16, n_times)
        16 longitudinal bipolar TUEV channels.  Native protocol is 5 s at
        200 Hz (``n_times=1000``); other sampling rates are resampled to 200 Hz
        before feature extraction.
    sfreq : float
        Sampling rate of ``X``.
    event_channels : int or array-like, optional
        Offending-channel index (0-based, in the 16 bipolar channels) used by
        the 4 morph2 event-channel features.  Scalar or one value per window;
        default 0.  The real cache gets this from the ``.rec`` first column.
    """
    X = _as_windows(X, name="tuev390")
    if X.shape[1] != TUEV_N_CHANNELS:
        raise ValueError(
            f"tuev390 expects 16 bipolar channels; got {X.shape[1]}")
    if not (np.isfinite(float(sfreq)) and float(sfreq) > 0):
        raise ValueError(f"tuev390 expects a positive sfreq; got {sfreq!r}")
    if abs(float(sfreq) - TUEV_FS) > 1e-6:
        frac = Fraction(float(sfreq)).limit_denominator(1000)
        X = resample_poly(X, int(TUEV_FS * frac.denominator),
                          int(frac.numerator), axis=-1)
    if X.shape[2] != TUEV_N_TIMES:
        raise ValueError(
            "tuev390 expects 5 s windows at 200 Hz (n_times=1000); "
            f"got n_times={X.shape[2]} at sfreq={float(sfreq):g} Hz")
    w = np.asarray(X, dtype=np.float32)
    n = len(w)
    ev = params.pop("event_channels", None)
    if params:
        raise ValueError(f"tuev390: unknown params {sorted(params)}")
    if ev is None:
        event_channels = np.zeros(n, dtype=int)
    else:
        event_channels = np.asarray(ev).reshape(-1)
        if event_channels.size == 1:
            event_channels = np.full(n, int(event_channels[0]), dtype=int)
        if event_channels.size != n:
            raise ValueError(
                f"tuev390: event_channels must be scalar or length {n}; "
                f"got {event_channels.size}")
        event_channels = event_channels.astype(int)
    if np.any((event_channels < 0) | (event_channels >= TUEV_N_CHANNELS)):
        raise ValueError("tuev390: event_channels must be in [0, 15]")
    feats = np.concatenate([_morph224(w), _morph2_166(w, event_channels)], axis=1)
    return np.asarray(feats, dtype=np.float32)


def _hmc_24d(X: np.ndarray, sfreq: float) -> np.ndarray:
    """24-d HMC block: 4 channels x 5 band log power + 4 log total power.

    Mirrors ``tools/hmc_rf.py:56-57`` / ``tools/hmc_feat_cache.py:54-57``:
    ``welch(..., nperseg=256, noverlap=128)`` and per-band mean PSD in the five
    native bands; total power is ``log10(var(channel))``.
    """
    f, psd = welch(X, fs=float(sfreq), nperseg=256, noverlap=128, axis=-1)
    # Flatten band-major, exactly like the research cache:
    # ``tools/hmc_feat_cache.py`` builds bp as (5 bands, 4 channels) and
    # ``reshape(-1)`` -> columns 0:4 delta, 4:8 theta, 8:12 alpha, 12:16
    # sigma, 16:20 beta, 20:24 total power.  ``hmc_test_oneshot.py`` then
    # slices ``X[:, 0:4]``/``4:8``/``8:12``/``12:16`` as de/th/al/be.
    bp = np.stack([
        np.log10(psd[:, :, (f >= lo) & (f < hi)].mean(axis=-1) + 1e-12)
        for lo, hi in HMC_BANDS
    ], axis=1)  # (n, 5 bands, 4 channels)
    tot = np.log10(np.var(X, axis=-1) + 1e-12)  # (n, 4)
    return np.concatenate([bp.reshape(len(X), -1), tot], axis=1)


def _context_indices(subjects: np.ndarray, epochs: np.ndarray) -> dict[int, np.ndarray]:
    """Research neighbour lookup: key ``(subject, epoch+/-k)`` -> row, else self."""
    key = {(str(s), int(e)): i for i, (s, e) in enumerate(zip(subjects, epochs))}
    n = len(epochs)
    out = {}
    for k in HMC_CONTEXT:
        idx = np.arange(n, dtype=int)
        for i, (s, e) in enumerate(zip(subjects, epochs)):
            idx[i] = key.get((str(s), int(e) + k), i)
        out[k] = idx
    return out


def hmc180(X: np.ndarray, sfreq: float, **params) -> np.ndarray:
    """HMC 180-d: 4 EEG bandpower + context/ratios.

    Parameters
    ----------
    X : (n_epochs, 4, n_times)
        30 s EEG epochs (F4-M1, C4-M1, O2-M1, C3-M2).  The research cache is
        256 Hz x 30 s (``n_times=7680``); other rates are accepted as long as
        the epoch lasts 30 s.
    sfreq : float
        Sampling rate of ``X``.
    subjects, epochs : array-like, optional
        Subject id and within-subject epoch number per row, used to build the
        +/-1..3 context exactly like ``tools/hmc_test_oneshot.py:78-87``.
        If omitted, all rows are treated as one subject with epochs
        ``0..n-1``.  Missing neighbours fall back to the current epoch.
    """
    X = _as_windows(X, name="hmc180")
    if X.shape[1] != HMC_N_CHANNELS:
        raise ValueError(f"hmc180 expects 4 EEG channels; got {X.shape[1]}")
    if not (np.isfinite(float(sfreq)) and float(sfreq) > 0):
        raise ValueError(f"hmc180 expects a positive sfreq; got {sfreq!r}")
    expected = int(round(HMC_EPOCH_S * float(sfreq)))
    if X.shape[2] != expected:
        raise ValueError(
            "hmc180 expects 30 s epochs (n_times="
            f"{expected} at sfreq={float(sfreq):g} Hz); got n_times={X.shape[2]}")
    n = len(X)
    subjects = params.pop("subjects", None)
    epochs = params.pop("epochs", None)
    if params:
        raise ValueError(f"hmc180: unknown params {sorted(params)}")
    if subjects is None:
        subjects = np.zeros(n, dtype=object)
    else:
        subjects = np.asarray(subjects).reshape(-1)
        if subjects.size != n:
            raise ValueError(f"hmc180: subjects must have length {n}; got {subjects.size}")
    if epochs is None:
        epochs = np.arange(n, dtype=int)
    else:
        epochs = np.asarray(epochs).reshape(-1)
        if epochs.size != n:
            raise ValueError(f"hmc180: epochs must have length {n}; got {epochs.size}")
    b = _hmc_24d(np.asarray(X, dtype=np.float64), float(sfreq)).astype(np.float32)
    eps = 1e-20
    de, th, al, be = b[:, 0:4], b[:, 4:8], b[:, 8:12], b[:, 12:16]
    rat = np.concatenate([th / (al + eps), al / (be + eps),
                          (de + th) / (al + be + eps)], axis=1).astype(np.float32)
    idx = _context_indices(subjects, epochs)
    ctx = [b[idx[k]] for k in HMC_CONTEXT]
    feats = np.concatenate([b, rat, *ctx], axis=1)
    if feats.shape[1] != 180:
        raise AssertionError(f"hmc180 internal dimension error: {feats.shape}")
    return np.asarray(feats, dtype=np.float32)
