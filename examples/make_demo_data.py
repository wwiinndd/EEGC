#!/usr/bin/env python3
"""Create a tiny synthetic EEG-like dataset for demos and smoke tests.

The signals are random noise plus a class-dependent 10 Hz oscillation.  They are
NOT real EEG recordings: no human subjects are involved and no clinical or
scientific claim should be drawn from them.  The purpose is to exercise the
full read -> split -> build -> apply path without shipping subject data.

Output layout (manual train/val split, NPZ):

    <out>/train.npz   X, labels, subjects, sfreq, unit_ids
    <out>/val.npz     X, labels, subjects, sfreq, unit_ids

X has shape (units, channels, samples).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def build_dataset(
    subjects: int = 8,
    trials: int = 6,
    channels: int = 4,
    samples: int = 400,
    sfreq: float = 200.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, y, subject_ids) as float32 / int64 / str arrays."""
    rng = np.random.default_rng(seed)
    t = np.arange(samples) / sfreq
    xs, ys, ids = [], [], []
    for subject in range(subjects):
        for trial in range(trials):
            label = trial % 2
            amplitude = 2.0 if label else 0.5
            carrier = amplitude * np.sin(2.0 * np.pi * 10.0 * t)[None, :]
            noise = rng.normal(0.0, 1.0, (channels, samples))
            xs.append(carrier + noise)
            ys.append(label)
            ids.append(f"S{subject:03d}")
    return (
        np.stack(xs).astype(np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(ids),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="?", default="demo", help="output directory")
    parser.add_argument("--subjects", type=int, default=8)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--channels", type=int, default=4)
    parser.add_argument("--samples", type=int, default=400)
    parser.add_argument("--sfreq", type=float, default=200.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=0.75,
        help="fraction of subjects used for training (manual split)",
    )
    args = parser.parse_args()

    if args.subjects < 2:
        parser.error("--subjects must be >= 2 to produce a non-empty validation split")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    x, y, subject_ids = build_dataset(
        subjects=args.subjects,
        trials=args.trials,
        channels=args.channels,
        samples=args.samples,
        sfreq=args.sfreq,
        seed=args.seed,
    )
    units = np.arange(len(x))
    n_train_subjects = max(1, int(round(args.subjects * args.train_fraction)))
    train_mask = np.array(
        [int(subject[1:]) < n_train_subjects for subject in subject_ids]
    )
    if train_mask.all() or not train_mask.any():
        parser.error("--train-fraction produced an empty split")

    for name, mask in (("train", train_mask), ("val", ~train_mask)):
        np.savez(
            out / f"{name}.npz",
            X=x[mask],
            labels=y[mask],
            subjects=subject_ids[mask],
            sfreq=np.float64(args.sfreq),
            unit_ids=units[mask],
        )
        print(f"{name}: {int(mask.sum())} units -> {out / (name + '.npz')}")

    print(
        f"total {len(x)} units, {args.channels} channels, {args.samples} samples "
        f"@ {args.sfreq} Hz (synthetic)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
