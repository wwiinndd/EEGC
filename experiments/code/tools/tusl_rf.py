#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tusl_rf.py — TUSL 3 类（slow/seiz/bckg）R/F 探索。

数据：`Epolepsy/TUSL`；每个 `.tse` 是一条 10 s 标注；共 100/100/100。
按 **患者分组 5 折 CV**（不另设 test；本数据集为探索轮）。
R：慢化/alpha/beta 连续分数；F：19 导 5 频带 bandpower/rel/stats + LDA/logreg。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import edfio
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path("/home/argonaut/DataDisk/Epolepsy/TUSL/edf")
FS = 256.0
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
CH = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8",
      "T3", "T4", "T5", "T6", "FZ", "CZ", "PZ"]
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15)]
CLS = {"bckg": 0, "slow": 1, "seiz": 2}


def anns() -> list[dict]:
    out = []
    for p in BASE.rglob("*.tse"):
        txt = p.read_text(errors="ignore").splitlines()
        for line in txt:
            parts = line.split()
            if len(parts) >= 4 and parts[2] in CLS:
                out.append({"edf": p.with_suffix("").with_suffix(".edf") if False else Path(str(p).replace("_" + p.stem.split("_")[-1] + ".tse", ".edf")),
                            "start": float(parts[0]), "stop": float(parts[1]), "y": CLS[parts[2]]})
    return out


def edf_segments(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    by_edf = {}
    for r in rows:
        by_edf.setdefault(r["edf"], []).append(r)
    X, y, pat = [], [], []
    for edf, rs in by_edf.items():
        e = edfio.read_edf(str(edf))
        labels = [s.label.replace("EEG ", "").split("-")[0].strip().upper() for s in e.signals]
        idx = [labels.index(c) if c in labels else None for c in CH]
        if any(i is None for i in idx):
            continue
        data = np.stack([e.signals[i].data for i in idx]).astype(np.float64)
        pat_id = edf.parts[-4]
        for r in rs:
            a, b = int(r["start"] * FS), int(r["stop"] * FS)
            if b > data.shape[1] or b - a < int(5 * FS):
                continue
            X.append(data[:, a:b]); y.append(r["y"]); pat.append(pat_id)
    return np.array(X), np.array(y), np.array(pat)


def feats(X: np.ndarray) -> np.ndarray:
    out = np.empty((len(X), 5, len(CH)), dtype=np.float32)
    for i in range(len(X)):
        f, p = welch(X[i], fs=FS, nperseg=512, noverlap=256, axis=-1)
        for b, (lo, hi) in enumerate(BANDS):
            out[i, b] = np.log10(p[:, (f >= lo) & (f < hi)].mean(axis=-1) + 1e-12)
    return out


def bank(F):
    rel = F - F.mean(axis=1, keepdims=True)
    asym = np.abs(F[:, :, [l for l, _ in PAIRS]] - F[:, :, [r for _, r in PAIRS]]).max(axis=2)
    return {"bp95": F.reshape(len(F), -1), "rel95": rel.reshape(len(F), -1),
            "stats": np.concatenate([F.mean(axis=2), F.std(axis=2), asym], axis=1)}


def clf(kind):
    if kind == "lda": return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args(argv)
    X, y, pat = edf_segments(anns())
    F = feats(X); B = bank(F)
    plans = ["bp95_lda", "bp95_logreg", "rel95_logreg", "stats_lda"]
    gkf = GroupKFold(n_splits=5); rows = []
    for plan in plans:
        key, kind = plan.rsplit("_", 1); pred = np.empty(len(y), dtype=int)
        for a, b in gkf.split(B[key], y, pat):
            m = clf(kind); m.fit(B[key][a], y[a]); pred[b] = m.predict(B[key][b])
        rows.append({"plan": plan, "ba": float(balanced_accuracy_score(y, pred)),
                     "kappa": float(cohen_kappa_score(y, pred)),
                     "weighted_f1": float(f1_score(y, pred, average="weighted"))})
    # R: slow = slow rel - alpha; seiz = beta + amplitude; bckg = alpha - slow
    def rfeat(F):
        slow = F[:, 0:2, :].mean(axis=(1, 2)); alpha = F[:, 2, :].mean(axis=1)
        beta = F[:, 3, :].mean(axis=1); amp = F.mean(axis=(1, 2))
        return slow, alpha, beta, amp
    s, a, b, amp = rfeat(F)
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    R = np.stack([z(a) - z(s), z(s) - z(a) + .3 * z(b), z(b) + .3 * z(amp)], axis=1)
    r_pred = R.argmax(axis=1)
    out = {"schema": "tusl_rf/v1", "n": int(len(y)), "classes": {"bckg": 0, "slow": 1, "seiz": 2},
           "R": {"ba": float(balanced_accuracy_score(y, r_pred)),
                 "kappa": float(cohen_kappa_score(y, r_pred)),
                 "weighted_f1": float(f1_score(y, r_pred, average="weighted"))},
           "F": rows, "cv": "patient-grouped 5-fold; no separate test",
           "note": "TUSL exploration; R/F both CV only"}
    p = Path(args.out); p.mkdir(parents=True, exist_ok=True)
    (p / "tusl_rf.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("n", len(y), "R", out["R"])
    for r in sorted(rows, key=lambda x: -x["ba"]): print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
