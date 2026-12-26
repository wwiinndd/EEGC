#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_tusl.py — TUSL full-data LOSO OOF, segment-level predictions.

Identical pipeline/splits to runs/exp-oof-full-20261125/run_tusl.py (pooled LOSO OOF
that produced the reported .7625): all 299 segments / 38 patients, longitudinal bipolar
8 pairs x 5 bands log10 bandpower (40-D), StandardScaler + SVC(C=3, balanced);
LeaveOneGroupOut by patient. Only LOSO is run (the report value is pooled LOSO OOF).

Output: runs/exp-metrics-full-20261126/tusl/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import save_dataset  # noqa: E402
from tusl_rf import BANDS, anns, edf_segments  # noqa: E402
from tusl_repeat_dev import bandpow  # noqa: E402

PAIRS = [(0, 2), (2, 4), (4, 6), (6, 8), (1, 3), (3, 5), (5, 7), (7, 9)]
CLASSES = [0, 1, 2]
NAMES = ["bckg", "slow", "seiz"]


def clf():
    return make_pipeline(StandardScaler(),
                         SVC(C=3.0, gamma="scale", class_weight="balanced",
                             probability=False))


def main() -> int:
    t0 = time.time()
    X, y, pat = edf_segments(anns())
    B = np.stack([X[:, a] - X[:, b] for a, b in PAIRS], axis=1)
    F = bandpow(B, BANDS).reshape(len(B), -1).astype(np.float64)
    groups = pat.astype(str)
    print(f"segments {F.shape} patients {len(np.unique(groups))} "
          f"classes {np.bincount(y).tolist()}", flush=True)

    folds = list(LeaveOneGroupOut().split(F, y, groups=groups))
    pred = np.empty(len(y), dtype=int)
    scores = np.zeros((len(y), 3))
    fold_of = np.zeros(len(y), dtype=int)
    per_fold = []
    for k, (tr, te) in enumerate(folds):
        m = clf().fit(F[tr], y[tr])
        pred[te] = m.predict(F[te])
        scores[te] = m.decision_function(F[te])
        fold_of[te] = k
        n_cls = len(np.unique(y[te]))
        ba = float(balanced_accuracy_score(y[te], pred[te])) if n_cls > 1 else None
        per_fold.append(ba)
        print(f"fold{k} patient {groups[te][0]} n{len(te)} "
              f"BA {ba if ba is None else round(ba,4)} {time.time()-t0:.0f}s", flush=True)

    save_dataset(
        "tusl", groups=groups, y_true=y, y_pred=pred, prob=None, scores=scores,
        class_order=CLASSES, class_names=NAMES, fold=fold_of,
        trial_id=[f"tusl#{g}/{i:03d}" for i, g in enumerate(groups.tolist())],
        meta={
            "protocol": "full LOSO (leave-one-patient-out), pooled OOF; segment-level",
            "report_value": 0.7625,
            "pipeline": ("longitudinal bipolar 8 pairs x 5 bands log10 bandpower (40-D) + "
                         "StandardScaler + SVC(C=3, gamma='scale', class_weight='balanced')"),
            "n_segments": int(len(y)),
            "splitter": "LeaveOneGroupOut() grouped by patient (38 folds)",
            "note": ("9/38 LOSO folds have a single-class test segment set (BA undefined); "
                     "all 299 segments are still in the pooled OOF predictions, which is "
                     "the reported .7625 value."),
            "source": ("re-run of runs/exp-oof-full-20261125/run_tusl.py (LOSO) with "
                       "prediction dump"),
            "score_note": ("SVC(probability=False) decision_function saved for rank-based "
                           "AUC; no calibrated probabilities, so no ECE"),
        })
    print(json.dumps({"pooled_oof_ba": float(balanced_accuracy_score(y, pred)),
                      "n_single_class_folds": sum(v is None for v in per_fold),
                      "elapsed_s": round(time.time() - t0, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
