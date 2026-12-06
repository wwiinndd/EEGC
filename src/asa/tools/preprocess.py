from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from ..core.errors import AsaError


@dataclass
class PreprocessSpec:
    bandpass: tuple[float, float] | None = (0.1, 40.0)
    notch: float | None = 50.0
    resample_hz: float | None = None
    window_s: float | None = None
    step_s: float | None = None
    # Profile/Supervisor decides what a unit is and whether arrays pass through
    # (see readers.UnitMapping). None keeps format defaults.
    unit_mapping: dict | None = None
    # B-scheme raw-EEG inputs (R87/R91): optionally select channels by name and
    # derive bipolar pairs *before* filtering/resampling/windowing.
    # ``channels`` keeps the given order; ``derive`` entries are [anode, cathode].
    channels: list[str] | None = None
    derive: list[list[str]] | None = None

    def __post_init__(self) -> None:
        if self.channels is not None:
            self.channels = [str(c) for c in self.channels] or None
        if self.derive is not None:
            pairs = []
            for pair in self.derive:
                if isinstance(pair, str) or len(pair) != 2:
                    raise AsaError("F-001", f"derive entries must be [anode, cathode] pairs: {pair!r}",
                                   {"reason": "INPUT_INVALID"})
                pairs.append([str(pair[0]), str(pair[1])])
            self.derive = pairs or None

    @classmethod
    def from_dict(cls, d: dict | None) -> "PreprocessSpec":
        d = d or {}
        bp = d.get("bandpass")
        if isinstance(bp, str):
            text = bp.replace("–", "-").replace(",", "-").replace("~", "-")
            parts = [p.strip() for p in text.split("-") if p.strip()]
            bp = [float(p) for p in parts] if len(parts) == 2 else None
        return cls(
            bandpass=tuple(float(v) for v in bp) if bp else None,
            notch=d.get("notch"),
            resample_hz=d.get("resample_hz"),
            window_s=d.get("window_s"),
            step_s=d.get("step_s"),
            unit_mapping=d.get("unit_mapping"),
            channels=d.get("channels"),
            derive=d.get("derive"),
        )

    def to_dict(self) -> dict:
        return {
            "bandpass": list(self.bandpass) if self.bandpass else None,
            "notch": self.notch,
            "resample_hz": self.resample_hz,
            "window_s": self.window_s,
            "step_s": self.step_s,
            "unit_mapping": self.unit_mapping,
            "channels": list(self.channels) if self.channels else None,
            "derive": [list(p) for p in self.derive] if self.derive else None,
        }


def _filter(X: np.ndarray, sfreq: float | None, spec: PreprocessSpec) -> np.ndarray:
    out = np.asarray(X, dtype=np.float64).copy()
    if not spec.bandpass and not spec.notch:
        # Feature-space inputs (feature-cache assets) carry no sampling rate and
        # need no signal filtering; avoid failing on ``sfreq=None``.
        return out
    if sfreq is None:
        raise ValueError("sfreq is required for bandpass/notch filtering")
    nyq = float(sfreq) / 2.0
    if spec.bandpass:
        lo, hi = spec.bandpass
        hi = min(hi, nyq * 0.99)
        if lo < hi:
            b, a = signal.butter(4, [lo / nyq, hi / nyq], btype="band")
            out = signal.filtfilt(b, a, out, axis=-1)
    if spec.notch and spec.notch < nyq:
        b, a = signal.iirnotch(spec.notch / nyq, 30.0)
        out = signal.filtfilt(b, a, out, axis=-1)
    return out


def _normalise_channel_name(name: str) -> str:
    """Loose channel-name key (handles MNE's ``EEG FP1-REF`` vs ``Fp1``)."""
    value = str(name).strip().upper()
    if value.startswith("EEG "):
        value = value[4:]
    if value.endswith("-REF"):
        value = value[:-4]
    return "".join(value.split())


def _channel_index(channel_names: list[str], requested: str) -> int:
    """Exact match first, then a unique case/prefix-normalised match."""
    names = [str(n) for n in channel_names]
    if requested in names:
        return names.index(requested)
    key = _normalise_channel_name(requested)
    matches = [i for i, name in enumerate(names) if _normalise_channel_name(name) == key]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise AsaError(
            "F-272",
            f"channel not found: {requested!r} (available: {names[:12]}{'...' if len(names) > 12 else ''})",
            {"reason": "INPUT_INCOMPATIBLE", "channel": requested, "available": names},
        )
    raise AsaError(
        "F-272",
        f"channel name is ambiguous after normalisation: {requested!r} -> {[names[i] for i in matches]}",
        {"reason": "INPUT_INCOMPATIBLE", "channel": requested,
         "matches": [names[i] for i in matches]},
    )


def output_channel_names(channel_names: list[str] | None, spec: PreprocessSpec) -> list[str] | None:
    """Channel names after ``spec.channels`` selection and ``spec.derive`` pairs."""
    if not spec.channels and not spec.derive:
        return list(channel_names) if channel_names is not None else None
    if channel_names is None:
        raise AsaError("F-272", "channel names are required for channels/derive",
                       {"reason": "INPUT_INCOMPATIBLE"})
    names = [str(n) for n in channel_names]
    if spec.channels:
        names = [names[_channel_index(names, c)] for c in spec.channels]
    if spec.derive:
        return [f"{a}-{b}" for a, b in spec.derive]
    return names


def _select_derive(X: np.ndarray, spec: PreprocessSpec,
                   channel_names: list[str] | None) -> np.ndarray:
    """Apply named channel selection and bipolar derivation (before filtering)."""
    if not spec.channels and not spec.derive:
        return X
    if X.ndim != 3:
        raise AsaError("F-272", f"channels/derive expect X (n, C, T); got {X.shape}",
                       {"reason": "INPUT_INCOMPATIBLE"})
    if channel_names is None:
        raise AsaError("F-272", "channel names are required for channels/derive",
                       {"reason": "INPUT_INCOMPATIBLE"})
    names = [str(n) for n in channel_names]
    if len(names) != X.shape[1]:
        raise AsaError(
            "F-272",
            f"channel name count {len(names)} != data channels {X.shape[1]}",
            {"reason": "INPUT_INCOMPATIBLE"},
        )
    current = names
    out = X
    if spec.channels:
        idx = [_channel_index(names, c) for c in spec.channels]
        out = out[:, idx, :]
        current = [names[i] for i in idx]
    if spec.derive:
        derived = []
        for a, b in spec.derive:
            ia, ib = _channel_index(current, a), _channel_index(current, b)
            derived.append(out[:, ia, :] - out[:, ib, :])
        out = np.stack(derived, axis=1)
    return out


def apply_preprocessing(X: np.ndarray, sfreq: float, spec: PreprocessSpec | None,
                        channel_names: list[str] | None = None) -> tuple[np.ndarray, float]:
    """X (n, C, T) -> selected/derived, filtered/resampled.

    ``channel_names`` are the names of ``X``'s channels; they are required when
    ``spec.channels``/``spec.derive`` are set.  Windowing is handled by readers/build.
    """
    spec = spec or PreprocessSpec()
    X = _select_derive(X, spec, channel_names)
    X = _filter(X, sfreq, spec)
    if spec.resample_hz and abs(spec.resample_hz - sfreq) > 1e-6:
        from math import gcd

        up = int(spec.resample_hz)
        down = int(round(sfreq))
        g = gcd(up, down)
        X = signal.resample_poly(X, up // g, down // g, axis=-1)
        sfreq = float(spec.resample_hz)
    return X, (float(sfreq) if sfreq is not None else None)


def window_signal(data: np.ndarray, sfreq: float, window_s: float | None,
                  step_s: float | None = None) -> np.ndarray:
    """Slice a continuous ``(n_channels, n_times)`` signal into windows.

    This is the second half of the research order: preprocess the continuous
    recording first (select/derive, band-pass/notch, resample), then call this
    helper.  ``data`` is already at ``sfreq``; no filtering happens here.
    ``window_s=None`` returns one whole-unit window ``(1, C, T)``.
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(f"window_signal expects (n_channels, n_times); got {data.shape}")
    if window_s is None:
        return data[None, ...]
    window_s = float(window_s)
    step_s = float(step_s or window_s)
    if window_s <= 0 or step_s <= 0:
        raise ValueError(f"window_s/step_s must be positive; got {window_s}/{step_s}")
    win = int(window_s * float(sfreq))
    stride = int(step_s * float(sfreq))
    if win <= 0 or win > data.shape[1]:
        raise ValueError(
            f"signal too short for window {window_s}s at {float(sfreq):g} Hz: "
            f"n_times={data.shape[1]}")
    n = int((data.shape[1] - window_s * float(sfreq)) // (step_s * float(sfreq))) + 1
    if n <= 0:
        raise ValueError(f"signal too short for window {window_s}s at {float(sfreq):g} Hz")
    return np.stack([data[:, i * stride:i * stride + win] for i in range(n)])
