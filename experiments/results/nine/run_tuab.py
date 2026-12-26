#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_tuab.py — TUAB full-data grouped 5-fold OOF, recording-level predictions.

Identical pipeline/splits to runs/exp-oof-full-20261125/run_tuab.py (which produced the
reported .8461): all 2,990 recordings / 409,083 windows, all128 features, HGB(300, lr .1,
leaves 63, balanced, seed 20261114), StratifiedGroupKFold(5, seed 20261125) by patient.
The only addition is writing per-recording predictions.

Output: runs/exp-metrics-full-20261126/tuab/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import save_dataset  # noqa: E402

CACHE = ROOT / "runs/exp154-tuab-rewindow-20261114/features_tuab.npz"
SEED = 20261125
CLASSES = [0, 1]
NAMES = ["normal", "abnormal"]


def main() -> int:
    t0 = time.time()
    d = np.load(CACHE)
    X = np.concatenate([d["X_bp80"], d["X_se16"], d["X_slope16"], d["X_tot16"]],
                       axis=1).astype(np.float32)
    y = d["y"].astype(int)
    fidx = d["file_idx"].astype(int)
    fpat = np.array([str(p) for p in d["file_patients"]])
    flab = np.array([0 if str(v) == "normal" else 1 for v in d["file_labels"]])
    groups = fpat[fidx]
    n_rec = len(fpat)
    print(f"windows {len(y)} patients {len(np.unique(groups))} recordings {n_rec}",
          flush=True)

    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(sgk.split(X, y, groups=groups))
    prob_oof = np.zeros(len(y))
    rec_prob = np.full(n_rec, np.nan)
    rec_fold = np.full(n_rec, -1, dtype=int)
    per_fold = []
    for k, (tr, te) in enumerate(folds):
        m = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
            class_weight="balanced", random_state=20261114)
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        prob_oof[te] = p
        for fid in np.unique(fidx[te]):
            rec_prob[fid] = prob_oof[fidx == fid].mean()
            rec_fold[fid] = k
        yt = flab[np.unique(fidx[te])]
        yp = (rec_prob[np.unique(fidx[te])] > 0.5).astype(int)
        ba = float(balanced_accuracy_score(yt, yp))
        per_fold.append({"fold": k, "recording_ba": ba})
        print(f"fold{k} recBA {ba:.4f} {time.time()-t0:.0f}s", flush=True)

    assert not np.isnan(rec_prob).any() and (rec_fold >= 0).all()
    rec_pred = (rec_prob > 0.5).astype(int)
    save_dataset(
        "tuab", groups=fpat, y_true=flab, y_pred=rec_pred,
        prob=np.stack([1 - rec_prob, rec_prob], 1), class_order=CLASSES,
        class_names=NAMES, fold=rec_fold,
        trial_id=[f"tuab#{i:04d}/{n}" for i, n in enumerate(fpat.tolist())],
        meta={
            "protocol": "full-5fold-grouped; recording-level (mean window probability > .5)",
            "report_value": 0.8461,
            "pipeline": ("all128 (bp80+se16+slope16+tot16) + HGB(max_iter=300, "
                         "learning_rate=.1, max_leaf_nodes=63, class_weight=balanced, "
                         "random_state=20261114), threshold .5"),
            "n_recordings": int(n_rec),
            "n_windows": int(len(y)),
            "splitter": "StratifiedGroupKFold(5, shuffle=True, random_state=20261125), groups=patient",
            "source": "re-run of runs/exp-oof-full-20261125/run_tuab.py with prediction dump",
        })
    print(json.dumps({"fold_ba": [f["recording_ba"] for f in per_fold],
                      "pooled_recording_ba": float(balanced_accuracy_score(flab, rec_pred)),
                      "elapsed_s": round(time.time() - t0, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
