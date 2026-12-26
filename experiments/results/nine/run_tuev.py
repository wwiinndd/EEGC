#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_tuev.py — TUEV full-data grouped 5-fold OOF, window-level predictions.

Identical pipeline/splits to runs/exp-oof-full-20261125-opt/run_tuev_reported.py
(reported_morph224_plus_morph2, which produced the reported .6737): all 112,237
windows (train 286 + val 73 + test 158 files); morph224 and morph2 each
StandardScaler + LogisticRegression(C=.5, balanced), equal-weight probability average;
StratifiedGroupKFold(5, seed 20261125); train/val grouped by patient prefix, official
test by recording index. Only the main reported variant is re-run here.

Output: runs/exp-metrics-full-20261126/tuev/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import save_dataset  # noqa: E402

BASE = ROOT / "runs/exp143-tuev-biot-rewindow-20261114/features_biot5s.npz"
MORPH = ROOT / "runs/exp161-tuev-morph5s-20261114/morph5s.npz"
MORPH2 = ROOT / "runs/exp163-tuev-morph2-20261114/morph2.npz"
SEED = 20261125
CLASSES = np.array([1, 2, 3, 4, 5, 6])
NAMES = ["spsw", "gped", "pled", "eyem", "artf", "bckg"]


def align(key_npz, key):
    m = np.load(key_npz)
    names = [str(x) for x in m["file_names"]]
    off, m_off = 0, {}
    for n, k in zip(names, m["nwin"]):
        m_off[n] = off
        off += int(k)
    return m[key], m_off


def clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, C=0.5,
                                            class_weight="balanced"))


def main() -> int:
    t0 = time.time()
    d = np.load(BASE)
    y = d["y"].astype(int)
    fidx = d["file_idx"].astype(int)
    fspl = np.array([str(s) for s in d["file_splits"]])
    fpref = np.array([str(p) for p in d["file_prefixes"]])
    fnames = np.array([str(n) for n in d["file_names"]])
    Xm, m_off = align(MORPH, "X_morph")
    Xm2, m2_off = align(MORPH2, "X_morph2")
    Xm_al = np.zeros((len(y), Xm.shape[1]), dtype=np.float32)
    Xm2_al = np.zeros((len(y), Xm2.shape[1]), dtype=np.float32)
    for i, name in enumerate(fnames):
        rows = np.where(fidx == i)[0]
        Xm_al[rows] = Xm[m_off[name]:m_off[name] + len(rows)]
        Xm2_al[rows] = Xm2[m2_off[name]:m2_off[name] + len(rows)]
    groups = np.empty(len(y), dtype=object)
    for i, name in enumerate(fnames):
        rows = np.where(fidx == i)[0]
        g = ("rec:" + name.split("_")[1]) if fspl[i] == "test" else ("pat:" + fpref[i])
        groups[rows] = g
    groups = groups.astype(str)
    print(f"windows {len(y)} files {len(fnames)} groups {len(np.unique(groups))}",
          flush=True)

    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(sgk.split(Xm_al, y, groups=groups))
    prob = np.zeros((len(y), 6))
    fold_of = np.zeros(len(y), dtype=int)
    per_fold = []
    for k, (tr, te) in enumerate(folds):
        p224 = clf().fit(Xm_al[tr], y[tr]).predict_proba(Xm_al[te])
        p2 = clf().fit(Xm2_al[tr], y[tr]).predict_proba(Xm2_al[te])
        prob[te] = 0.5 * p224 + 0.5 * p2
        fold_of[te] = k
        pred = CLASSES[prob[te].argmax(1)]
        ba = float(balanced_accuracy_score(y[te], pred))
        per_fold.append(ba)
        print(f"fold{k} BA {ba:.4f} {time.time()-t0:.0f}s", flush=True)

    pred_all = CLASSES[prob.argmax(1)]
    save_dataset(
        "tuev", groups=groups, y_true=y, y_pred=pred_all, prob=prob,
        class_order=CLASSES, class_names=NAMES, fold=fold_of,
        trial_id=[f"tuev#{i:06d}" for i in range(len(y))],
        meta={
            "protocol": "full-5fold-grouped; window-level",
            "report_value": 0.6737,
            "pipeline": ("morph224 (+) morph2 equal-weight probability average; each arm "
                         "StandardScaler + LogisticRegression(C=.5, balanced); argmax"),
            "n_windows": int(len(y)),
            "n_files": int(len(fnames)),
            "splitter": "StratifiedGroupKFold(5, shuffle=True, random_state=20261125)",
            "grouping_key": ("train/val: patient prefix; official test: recording index "
                             "(no patient key in official TUEV eval)"),
            "source": ("re-run of runs/exp-oof-full-20261125-opt/run_tuev_reported.py "
                       "(reported_morph224_plus_morph2) with prediction dump"),
        })
    print(json.dumps({"per_fold_ba": per_fold, "mean": float(np.mean(per_fold)),
                      "pooled": float(balanced_accuracy_score(y, pred_all)),
                      "elapsed_s": round(time.time() - t0, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
