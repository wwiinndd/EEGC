#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_rf.py — ADFTD（3 类 A/C/F）的 R / F 两臂。

数据：`/home/argonaut/DataDisk/ADFTD/` BIDS；88 被试；每被试一个 eyes-closed .set，
19 导 @500 Hz，约 600 s。标签：participants.tsv Group ∈ {A, C, F}。
划分：按组分层 70/30（确定性：每组按 subject id 排序取前 70% train）。
R：慢化/alpha 衰减先验（A/F vs C）；A/F 之间用额颞不对称做弱区分。
F：train 内被试分组 5 折选 plan；test 只跑一次。
指标：BA/Kappa/Weighted F1。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("/home/argonaut/DataDisk/ADFTD")
FS = 500.0
SEG_S = 10.0
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
CH = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8",
      "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
GROUP = {"C": 0, "A": 1, "F": 2}
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15)]


def subjects() -> list[dict]:
    rows = list(csv.DictReader(open(BASE / "participants.tsv", encoding="utf-8"), delimiter="\t"))
    out = []
    for r in rows:
        sid = r["participant_id"]
        p = BASE / sid / "eeg" / f"{sid}_task-eyesclosed_eeg.set"
        if p.is_file():
            out.append({"sid": sid, "group": GROUP[r["Group"].strip().upper()], "path": p})
    return out


def read_feats(path: Path) -> np.ndarray:
    import mne
    raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
    data = raw.get_data().astype(np.float64)
    names = [c for c in raw.ch_names]
    idx = [names.index(c) for c in CH if c in names]
    data = data[idx]
    seg = int(SEG_S * FS)
    n = min(60, data.shape[1] // seg)
    data = data[:, : n * seg].reshape(len(idx), n, seg).transpose(1, 0, 2)  # (n,ch,seg)
    f, psd = welch(data, fs=FS, nperseg=min(1024, seg), noverlap=min(512, seg // 2), axis=-1)
    parts = []
    for lo, hi in BANDS:
        parts.append(np.log10(psd[..., (f >= lo) & (f < hi)].mean(axis=-1) + 1e-12))
    return np.stack(parts, axis=1)  # (n,5,19)


def bank(F: np.ndarray) -> dict[str, np.ndarray]:
    rel = F - F.mean(axis=1, keepdims=True)
    left = [l for l, _ in PAIRS]; right = [r for _, r in PAIRS]
    asym = np.abs(F[:, :, left] - F[:, :, right]).max(axis=2)
    return {"bp95": F.reshape(len(F), -1), "rel95": rel.reshape(len(F), -1),
            "stats": np.concatenate([F.mean(axis=2), F.std(axis=2), asym], axis=1)}


def clf(kind):
    if kind == "lda":
        return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


def file_ba(recs, y, prob):
    by = {}
    for r, t, p in zip(recs, y, prob):
        by.setdefault(r, []).append((int(t), float(p)))
    yt, pp = [], []
    for r, rows in by.items():
        yt.append(rows[0][0]); pp.append(float(np.mean([x[1] for x in rows])))
    yp = [int(np.argmax(np.bincount([int(x[1] >= .5) for x in v], minlength=2))) for v in by.values()]
    return yt, pp


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args(argv)
    items = subjects()
    # stratified 70/30
    train, test = [], []
    for g in sorted(GROUP.values()):
        gs = sorted([it for it in items if it["group"] == g], key=lambda x: x["sid"])
        k = max(1, int(round(len(gs) * 0.7)))
        train += gs[:k]; test += gs[k:]
    data = {}
    for it in items:
        data[it["sid"]] = {"F": read_feats(it["path"]), "y": it["group"]}
    tr = [data[it["sid"]] for it in train]; te = [data[it["sid"]] for it in test]

    def stack(ds):
        X = np.concatenate([d["F"] for d in ds]); y = np.concatenate([[d["y"]] * len(d["F"]) for d in ds])
        rec = np.concatenate([[f"r{i}"] * len(d["F"]) for i, d in enumerate(ds)])
        sub = np.concatenate([[i] * len(d["F"]) for i, d in enumerate(ds)])
        return X, y, rec, sub

    Xtr, ytr, rtr, str_ = stack(tr); Xte, yte, rte, ste = stack(te)
    btr, bte = bank(Xtr), bank(Xte)
    groups = np.array(str_); plans = [("bp95_lda", "bp95", "lda"), ("bp95_logreg", "bp95", "logreg"),
                                      ("rel95_logreg", "rel95", "logreg"), ("stats_lda", "stats", "lda")]
    rows = []
    for pid, key, cl in plans:
        scores = []
        for a, b in GroupKFold(n_splits=4).split(btr[key], ytr, groups):
            m = clf(cl); m.fit(btr[key][a], ytr[a]); p = m.predict(btr[key][b])
            scores.append(balanced_accuracy_score(ytr[b], p))
        rows.append({"plan": pid, "cv_ba": float(np.mean(scores))})
    best = max(rows, key=lambda r: r["cv_ba"])
    m = clf(best["plan"].split("_")[-1]); m.fit(btr[best["plan"].split("_")[0]], ytr)
    pte = m.predict(bte[best["plan"].split("_")[0]])
    F = {"ba": float(balanced_accuracy_score(yte, pte)), "kappa": float(cohen_kappa_score(yte, pte)),
         "weighted_f1": float(f1_score(yte, pte, average="weighted")), "plans": rows, "selected": best}
    # R: slow up, alpha down, asymmetry
    # file-level mean over windows
    ftr = np.array([d["F"].mean(axis=0) for d in tr]); fte = np.array([d["F"].mean(axis=0) for d in te])
    def rfeat(f):
        slow = f[:, 0:2, :].mean(axis=(1, 2)); alpha = f[:, 2, :].mean(axis=1)
        asym = np.abs(f[:, :, [l for l, _ in PAIRS]] - f[:, :, [r for _, r in PAIRS]]).max(axis=2).mean(axis=1)
        return np.stack([slow, alpha, asym], axis=1)
    Rtr, Rte = rfeat(ftr), rfeat(fte)
    # class scores: C=normal (low slow, high alpha), A/F=abnormal; A/F separated by asym
    def rscore(R):
        return np.stack([-R[:, 0] + R[:, 1], R[:, 0] - R[:, 1] - R[:, 2], R[:, 0] - R[:, 1] + R[:, 2]], axis=1)
    r_pred = rscore(Rte).argmax(axis=1)
    y_te_files = [d["y"] for d in te]
    R = {"ba": float(balanced_accuracy_score(y_te_files, r_pred)),
         "kappa": float(cohen_kappa_score(y_te_files, r_pred)),
         "weighted_f1": float(f1_score(y_te_files, r_pred, average="weighted"))}
    out = {"schema": "adftd_rf/v1",
           "split": {"train": len(train), "test": len(test), "groups": {str(k): sum(1 for it in items if it["group"] == k) for k in GROUP.values()}},
           "R": R, "F": F, "chance": 1 / 3,
           "note": "ADFTD; stratified 70/30 by group; R threshold-free scores; F plan selection train-only"}
    p = Path(args.out); p.mkdir(parents=True, exist_ok=True)
    (p / "adftd_rf.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("R", R); print("F", {k: F[k] for k in ("ba", "kappa", "weighted_f1")}, "selected", best)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
