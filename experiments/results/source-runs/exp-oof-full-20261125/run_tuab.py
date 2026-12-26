#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_tuab.py — TUAB full-data grouped 5-fold CV (exploratory OOF, no held-out test).

Protocol (per notes/task-oof-full-4ds-2026-11-25.md, §1/§2):
  - data: ALL TUAB recordings in the cached 16-bipolar/10 s/200 Hz re-window
    (train+val+official eval), features = X_bp80 + X_se16 + X_slope16 + X_tot16 (128-D);
  - pipeline unchanged from the reported config: HGB(max_iter=300, lr=.1, leaves=63,
    class_weight=balanced, random_state=20261114), threshold .5;
  - grouping: patient = file_patients[file_idx]; StratifiedGroupKFold(5, shuffle,
    random_state=20261125) over windows;
  - primary metric: recording-level BA (mean window probability per recording), the
    official TUAB unit; window-level BA reported as secondary.

Output: runs/exp-oof-full-20261125/tuab/results.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "runs/exp154-tuab-rewindow-20261114/features_tuab.npz"
OUT = ROOT / "runs/exp-oof-full-20261125/tuab"
SEED = 20261125
N_FOLDS = 5


def recording_ba(file_idx, prob, y_file_by_fid):
    ids = np.unique(file_idx)
    y_true, y_pred = [], []
    for fid in ids:
        p = prob[file_idx == fid].mean()
        y_true.append(y_file_by_fid[int(fid)])
        y_pred.append(int(p > 0.5))
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(balanced_accuracy_score(y_true, y_pred)), int(len(ids)), y_true, y_pred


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
    print(f"windows {len(y)} patients {len(np.unique(groups))} recordings {len(fpat)}",
          flush=True)

    sgk = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(sgk.split(X, y, groups=groups))
    prob_oof = np.zeros(len(y))
    per_fold = []
    for k, (tr, te) in enumerate(folds):
        m = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
            class_weight="balanced", random_state=20261114)
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[te])[:, 1]
        prob_oof[te] = p
        rec_ba, n_rec, yt, yp = recording_ba(fidx[te], p, flab)
        win_ba = float(balanced_accuracy_score(y[te], (p > 0.5).astype(int)))
        per_fold.append({
            "fold": k,
            "n_train_windows": int(len(tr)),
            "n_test_windows": int(len(te)),
            "n_test_recordings": n_rec,
            "n_test_patients": int(len(np.unique(groups[te]))),
            "recording_ba": rec_ba,
            "window_ba": win_ba,
            "recording_kappa": float(cohen_kappa_score(yt, yp)),
        })
        print(f"fold{k} recBA {rec_ba:.4f} winBA {win_ba:.4f} "
              f"({n_rec} rec, {len(np.unique(groups[te]))} pat) {time.time()-t0:.0f}s",
              flush=True)

    rec_ba_all, n_rec_all, yt_all, yp_all = recording_ba(fidx, prob_oof, flab)
    win_ba_all = float(balanced_accuracy_score(y, (prob_oof > 0.5).astype(int)))
    bas = [f["recording_ba"] for f in per_fold]
    res = {
        "dataset": "TUAB",
        "protocol": "full-5fold-grouped",
        "label": "full-data cross-validation; no held-out test; exploratory",
        "n_samples": int(len(y)),
        "n_samples_unit": "window",
        "n_recordings": int(len(fpat)),
        "n_groups": int(len(np.unique(groups))),
        "n_folds": N_FOLDS,
        "grouping_key": "patient = file_patients[file_idx] (all recordings of a patient in the same fold)",
        "pipeline": "all128 (bp80+se16+slope16+tot16) + HistGradientBoostingClassifier("
                    "max_iter=300, learning_rate=0.1, max_leaf_nodes=63, "
                    "class_weight=balanced, random_state=20261114), threshold 0.5",
        "seed": SEED,
        "evaluation_unit": "recording (mean window probability), primary; window-level secondary",
        "balanced_accuracy_mean": float(np.mean(bas)),
        "balanced_accuracy_sd": float(np.std(bas, ddof=1)),
        "per_fold_ba": bas,
        "per_fold": per_fold,
        "oof_recording_ba": rec_ba_all,
        "oof_window_ba": win_ba_all,
        "fold_ids": {"splitter": "StratifiedGroupKFold(n_splits=5, shuffle=True)",
                     "random_state": SEED},
        "data_source": "runs/exp154-tuab-rewindow-20261114/features_tuab.npz",
        "notes": (
            "Full-data CV over train+val+official eval (2990 recordings / 409,083 windows, "
            "2328 patients). The cache was built with the same 16-bipolar/10 s/200 Hz protocol "
            "as the reported pipeline; no reselection or retuning. Per-fold BA is computed at "
            "the recording level (mean window probability > 0.5), matching the reported "
            "tuab-f-e2-final unit; window-level BA is also stored. The task book quotes "
            "'1,660 patients' for TUAB; the actual full-data cache has 2328 unique patient "
            "prefixes (1,660 is the official-train patient count). HGB fits are per fold on "
            "windows, groups=patient."
        ),
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")
    print(json.dumps({k: res[k] for k in (
        "balanced_accuracy_mean", "balanced_accuracy_sd", "per_fold_ba",
        "oof_recording_ba", "oof_window_ba", "elapsed_s")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
