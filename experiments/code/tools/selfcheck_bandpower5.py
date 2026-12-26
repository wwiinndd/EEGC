#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""selfcheck_bandpower5.py — 多频带特征族的数值/形状自检（用 .venv-analysis 跑）。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from primitives import MULTIBAND, bandpass_epochs, bandpower_multiband_features, fit_predict_features  # noqa: E402


def main() -> int:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4, 3, 200))
    F = bandpower_multiband_features(X, 200.0)
    manual = np.concatenate([np.log(np.var(bandpass_epochs(X, 200.0, b), axis=-1) + 1e-12)
                             for _, b in MULTIBAND], axis=1)
    assert F.shape == (4, 3 * len(MULTIBAND)), F.shape
    assert np.allclose(F, manual)
    y = np.array([0, 1, 2] * 10)
    G = rng.normal(size=(30, 6))
    yhat, conf = fit_predict_features(G[:20], y[:20], G[20:], "lda")
    assert len(yhat) == 10 and len(conf) == 10
    print("PASS: bandpower5 shape/value + fit_predict_features")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
