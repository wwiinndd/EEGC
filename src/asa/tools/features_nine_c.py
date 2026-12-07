"""Feature ports for the nine tasks: Workload 1,995-d, ADFTD 190-d and
TDBrain 1,885-d.

Self-contained task-specific feature sets written for the
``feature_fn(X, sfreq, **params) -> (n, dim)`` convention.  Nothing here is
registered in ``features.py``; only numpy/scipy are used, and the two
tangent maps are implemented directly (no pyriemann dependency).

The three functions accept ``X`` of shape ``(n_windows, n_channels, n_times)``
and return ``(n_windows, dim)`` float64.

``workload1995``
    Multi-scale tangent features: a 4 s tangent block (5 bands x 19 channels =
    950) and a 2 s tangent block (950), plus 95 relative band-power features.
    The 2 s tangent uses the first 2 s of each 4 s window.

``adftd190``
    5-band log band power: a per-subject z-scored block (95) followed by the
    band-mean block (95).  Batch statistics are used unless ``stats`` is passed;
    pass frozen train-side statistics when applying.

``tdbrain1885``
    5-band tangent features (1,755) plus band power (130) over 26 channels.
    The tangent reference is the Riemannian mean of the band covariances; pass
    ``reference`` to freeze train-side references, otherwise it is estimated
    from the supplied batch.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import eigh as _eigh
from scipy.signal import butter, sosfiltfilt, welch

BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
TDBRAIN_CHANNELS = 26
TDBRAIN_TANGENT_DIM = 1755
TDBRAIN_BP_DIM = 130
TDBRAIN_DIM = TDBRAIN_TANGENT_DIM + TDBRAIN_BP_DIM


# ---------------------------------------------------------------------------
# validation / small linear-algebra helpers
# ---------------------------------------------------------------------------
def _as_windows(X: np.ndarray, *, name: str, min_channels: int = 2,
                min_times: int = 2) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim != 3:
        raise ValueError(f"{name} expects X (n_windows, n_channels, n_times); "
                         f"got shape {X.shape}")
    if not np.issubdtype(X.dtype, np.number):
        raise ValueError(f"{name} expects a numeric X; got dtype {X.dtype}")
    if X.shape[0] < 1:
        raise ValueError(f"{name} needs at least one window")
    if X.shape[1] < min_channels:
        raise ValueError(f"{name} needs at least {min_channels} channels; "
                         f"got {X.shape[1]}")
    if X.shape[2] < min_times:
        raise ValueError(f"{name} needs at least {min_times} time samples; "
                         f"got {X.shape[2]}")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} expects finite X (no NaN/Inf)")
    return np.asarray(X, dtype=np.float64)


def _check_sfreq(sfreq: float, name: str) -> float:
    try:
        sfreq = float(sfreq)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: sfreq must be a positive number") from exc
    if not np.isfinite(sfreq) or sfreq <= 0:
        raise ValueError(f"{name}: sfreq must be a positive number; got {sfreq!r}")
    return sfreq


def _sym(A: np.ndarray) -> np.ndarray:
    return (A + A.T) / 2.0


def _sym_sqrtm(A: np.ndarray, inverse: bool = False, eps: float = 1e-8) -> np.ndarray:
    """Symmetric square root / inverse square root (``tdbrain_riemann.py:31``)."""
    A = _sym(A)
    w, V = _eigh(A)
    w = np.clip(w, eps, None)
    w = 1.0 / np.sqrt(w) if inverse else np.sqrt(w)
    return (V * w) @ V.T


def _sym_logm(A: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    A = _sym(A)
    w, V = _eigh(A)
    w = np.clip(w, eps, None)
    return (V * np.log(w)) @ V.T


def _sym_expm(T: np.ndarray) -> np.ndarray:
    T = _sym(T)
    w, V = _eigh(T)
    return (V * np.exp(w)) @ V.T


def _riemann_mean(covs: np.ndarray, tol: float = 1e-7, maxiter: int = 40) -> np.ndarray:
    """Karcher/Riemannian mean."""
    M = covs.mean(axis=0)
    for _ in range(maxiter):
        Mis = _sym_sqrtm(M, inverse=True)
        T = np.mean([_sym_logm(Mis @ C @ Mis) for C in covs], axis=0)
        if np.linalg.norm(T) < tol:
            break
        Ms = _sym_sqrtm(M)
        M = Ms @ _sym_expm(T) @ Ms
    return M


def _tangent_feats(covs: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Whiten by ``ref`` then vectorise logm.

    Off-diagonal upper-triangle entries are multiplied by sqrt(2).
    """
    Ris = _sym_sqrtm(ref, inverse=True)
    ch = ref.shape[0]
    iu = np.triu_indices(ch)
    off = iu[0] != iu[1]
    out = np.empty((len(covs), len(iu[0])), dtype=np.float64)
    for i, C in enumerate(covs):
        T = _sym_logm(Ris @ C @ Ris)
        v = T[iu]
        v[off] *= np.sqrt(2.0)
        out[i] = v
    return out


def _zy_tangent(covs: np.ndarray) -> np.ndarray:
    """Tangent helper that uses ``eigh`` directly (no reference whitening).

    Differs from :func:`_tangent_feats`: it uses ``eigh`` directly on the
    covariance (no reference whitening) and weights both diagonal and
    off-diagonal upper-triangle entries with sqrt(2) except the diagonal.
    """
    n, ch, _ = covs.shape
    iu = np.triu_indices(ch)
    wts = np.full(len(iu[0]), np.sqrt(2.0))
    wts[iu[0] == iu[1]] = 1.0
    out = np.empty((n, len(iu[0])), dtype=np.float64)
    for i in range(n):
        ev, evec = np.linalg.eigh(covs[i])
        logc = (evec * np.log(np.maximum(ev, 1e-12))) @ evec.T
        out[i] = logc[iu] * wts
    return out


def _zy_block_cov(x: np.ndarray) -> np.ndarray:
    """Covariance with 1e-6 trace regularisation (``zyma_neurolm_protocol.py:113``)."""
    n, ch, t = x.shape
    z = x - x.mean(axis=-1, keepdims=True)
    covs = np.einsum("nct,ndt->ncd", z, z) / (t - 1)
    reg = 1e-6 * np.maximum(np.trace(covs, axis1=1, axis2=2) / ch, 1e-20)
    covs += reg[:, None, None] * np.eye(ch)[None]
    return covs


def _band_covariances(X: np.ndarray, sfreq: float) -> np.ndarray:
    """Per-band covariance (5, n, ch, ch); ``np.cov`` with ddof=1."""
    covs = []
    for lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype="bandpass", fs=sfreq, output="sos")
        xb = sosfiltfilt(sos, X, axis=-1)
        xb = xb - xb.mean(axis=-1, keepdims=True)
        covs.append(np.einsum("nct,ndt->ncd", xb, xb) / (xb.shape[-1] - 1))
    return np.stack(covs, axis=0)


# ---------------------------------------------------------------------------
# 1) Workload / Zyma 1995-d
# ---------------------------------------------------------------------------
def workload1995(X: np.ndarray, sfreq: float, **_) -> np.ndarray:
    """Multi-scale tangent Workload features: 950 + 950 + 95 = 1,995 (19 ch, 4 s).

    ``X`` is ``(n_windows, n_channels, n_times)`` with 4 s windows; for 19
    channels at 200 Hz that is ``(n, 19, 800)`` and the output is
    ``(n, 1995)``.  Blocks, in reference order:

    1. 4 s tangent: for each of the 5 bands, band-pass the 4 s window, compute
       the regularised block covariance and map it to the tangent space
       (19*20/2 = 190 per band -> 950);
    2. 2 s tangent: same bands on the first 2 s of the 4 s window (950);
    3. relative bandpower: Welch (``nperseg=sfreq``, ``noverlap=sfreq/2``) on
       the 4 s window, 5 bands x 19 channels, normalised by total band power
       and ``log10`` (95).

    The 2 s half-window matches the 4 s/hop-2 s grid (window ``i``
    starts at ``2 i``; its first 2 s is the 2 s window ``i``).  The
    code filters the whole 60 s record before slicing; here each supplied
    window is filtered (window-only API), a documented edge-effect deviation.
    """
    sfreq = _check_sfreq(sfreq, "workload1995")
    X = _as_windows(X, name="workload1995")
    n, ch, t = X.shape
    need = int(round(4.0 * sfreq))
    if t < need:
        raise ValueError(f"workload1995 expects 4 s windows at sfreq={sfreq:g} "
                         f"({need} samples); got {t}")
    half = int(round(2.0 * sfreq))

    tan4, tan2 = [], []
    for lo, hi in BANDS:
        sos = butter(4, [lo, hi], btype="bandpass", fs=sfreq, output="sos")
        fb = sosfiltfilt(sos, X, axis=-1)
        tan4.append(_zy_tangent(_zy_block_cov(fb)))
        tan2.append(_zy_tangent(_zy_block_cov(fb[:, :, :half])))

    nperseg = int(round(sfreq))
    if nperseg > t:
        nperseg = t
    f, pxx = welch(X, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    bp = np.empty((n, len(BANDS), ch), dtype=np.float64)
    for b, (lo, hi) in enumerate(BANDS):
        m = (f >= lo) & (f < hi)
        bp[:, b, :] = pxx[:, :, m].sum(axis=-1)
    rel = bp / np.maximum(bp.sum(axis=1, keepdims=True), 1e-20)
    bp_rel = np.log10(np.maximum(rel, 1e-20)).transpose(0, 2, 1).reshape(n, -1)
    return np.concatenate([*tan4, *tan2, bp_rel], axis=1)


# ---------------------------------------------------------------------------
# 2) ADFTD 190-d
# ---------------------------------------------------------------------------
def _parse_stats(stats) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(stats, dict):
        mean, std = stats.get("mean"), stats.get("std")
    elif isinstance(stats, (tuple, list)) and len(stats) == 2:
        mean, std = stats
    else:
        raise ValueError('adftd190: stats must be {"mean": ..., "std": ...} '
                         "or a (mean, std) pair")
    mean = np.asarray(mean, dtype=np.float64).reshape(-1)
    std = np.asarray(std, dtype=np.float64).reshape(-1)
    if mean.shape != std.shape or mean.size != len(BANDS):
        raise ValueError("adftd190: stats must have one value per band (5)")
    return mean.reshape(-1, 1), std.reshape(-1, 1)


def adftd190(X: np.ndarray, sfreq: float, stats=None, **_) -> np.ndarray:
    """ADFTD 190-d log bandpower: ``zsubj (95) (+) mean (95)``.

    ``X`` is ``(n_segments, n_channels, n_times)``; the reference protocol uses
    non-overlapping 1 s / 256 Hz segments, so for 19 channels the output is
    ``(n, 190)``.  Per segment the five-band log10 bandpower ``A`` is computed with
    a single Welch (
    ``nperseg=min(sfreq, n_times)``, no overlap, band **mean** power + 1e-20).
    Then, in this order:

    - ``zsubj`` = (A - mean(A over segments and channels)) /
      (std(A over segments and channels) + 1e-9) for each window
      (5 x ch = 95 per row);
    - ``mean`` = A for each window (5 x ch = 95 per row).

    A subject-level variant averages the z values over segments to one
    95-d subject vector; that aggregation is left
    to the caller/adaptation, so this function returns one 190-d row per input
    window.  ``stats`` may freeze the per-band mean/std used by ``zsubj``
    (the reference fits these per subject; for apply pass train-side stats).  When
    omitted they are estimated from ``X`` (batch-transductive), matching the
    per-subject ``zsubj`` when ``X`` is that subject's segment batch.
    """
    sfreq = _check_sfreq(sfreq, "adftd190")
    X = _as_windows(X, name="adftd190", min_times=4)
    n, ch, t = X.shape
    nperseg = min(int(round(sfreq)), t)
    f, pxx = welch(X, fs=sfreq, nperseg=nperseg, noverlap=0, axis=-1)
    A = np.empty((n, len(BANDS), ch), dtype=np.float64)
    for b, (lo, hi) in enumerate(BANDS):
        m = (f >= lo) & (f < hi)
        A[:, b, :] = np.log10(pxx[:, :, m].mean(axis=-1) + 1e-20)

    if stats is None:
        mu = A.mean(axis=(0, 2), keepdims=True)   # (1, 5, 1)
        sd = A.std(axis=(0, 2), keepdims=True)
    else:
        mu, sd = _parse_stats(stats)              # (5, 1)
        mu = mu.reshape(1, len(BANDS), 1)
        sd = sd.reshape(1, len(BANDS), 1)
    # One row per input window: zsubj block (95) + raw-mean block (95).
    # A subject-level variant additionally averages the z block over segments;
    # that subject-level aggregation is left to the caller/adaptation.
    z = ((A - mu) / (sd + 1e-9)).reshape(n, -1)
    mean = A.reshape(n, -1)
    return np.concatenate([z, mean], axis=1)


# ---------------------------------------------------------------------------
# 3) TDBrain 1885-d
# ---------------------------------------------------------------------------
def _parse_reference(reference, ch: int) -> list[np.ndarray]:
    if isinstance(reference, dict):
        refs = [reference.get(i, reference.get(str(i))) for i in range(len(BANDS))]
    else:
        refs = list(reference)
    if len(refs) != len(BANDS):
        raise ValueError(f"tdbrain1885: reference must contain {len(BANDS)} "
                         f"band covariance matrices; got {len(refs)}")
    out = []
    for r in refs:
        arr = np.asarray(r, dtype=np.float64)
        if arr.shape != (ch, ch):
            raise ValueError(f"tdbrain1885: reference band shape {arr.shape} "
                             f"!= expected {(ch, ch)}")
        out.append(_sym(arr))
    return out


def tdbrain1885(X: np.ndarray, sfreq: float, reference=None, **_) -> np.ndarray:
    """TDBrain 1,885-d: 5-band tangent 1,755 + bandpower 130 (26 channels).

    ``X`` is ``(n_windows, n_channels, n_times)``.  For 26 channels
    and 5 bands the output is
    ``(n, 1755 + 130) = (n, 1885)``.  Per band:

    - band-pass 1-45 Hz into the 5 bands (4th-order Butterworth, zero phase),
      centre each window, covariance with ``ddof=1`` (``np.cov``);
    - whiten with the Riemannian mean ``reference`` and vectorise ``logm``
      (upper triangle, off-diagonal x sqrt(2)): 26*27/2 = 351 per band;
    - bandpower: Welch with ``nperseg=min(1024, n_times)`` /
      ``noverlap=nperseg // 2``, ``log10`` of the band **mean** power, 5 x 26 = 130.

    ``reference`` is ``(5, ch, ch)`` or a list/dict of 5 band covariance
    matrices.  If omitted, the Riemannian mean is estimated from ``X``
    (batch-transductive); pass train-side references for a frozen apply model,
    because the reference tangent cache fits references on training folds
    only.
    """
    sfreq = _check_sfreq(sfreq, "tdbrain1885")
    X = _as_windows(X, name="tdbrain1885")
    n, ch, t = X.shape
    covs = _band_covariances(X, sfreq)
    if reference is None:
        refs = [_riemann_mean(covs[b]) for b in range(len(BANDS))]
    else:
        refs = _parse_reference(reference, ch)
    tan = np.concatenate([_tangent_feats(covs[b], refs[b])
                          for b in range(len(BANDS))], axis=1)

    nperseg = min(1024, t)
    f, pxx = welch(X, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    bp = np.empty((n, len(BANDS), ch), dtype=np.float64)
    for b, (lo, hi) in enumerate(BANDS):
        m = (f >= lo) & (f < hi)
        bp[:, b, :] = np.log10(pxx[:, :, m].mean(axis=-1) + 1e-12)
    bp = bp.reshape(n, -1)
    return np.concatenate([tan, bp], axis=1)


#: Convenience map for callers that want the B-plan functions without touching
#: the default registry in ``features.py``.
FEATURES_NINE_C = {
    "workload1995": workload1995,
    "adftd190": adftd190,
    "tdbrain1885": tdbrain1885,
}
