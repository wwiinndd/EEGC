#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_tusl.py — TUSL full-data grouped CV (5-fold + LOSO), exploratory OOF.

Protocol (per notes/task-oof-full-4ds-2026-11-25.md, §1/§2):
  - data: all TUSL segments (299 / 38 patients), 19 ch / 10 s / 256 Hz;
  - features: longitudinal bipolar 8 pairs x 5 bands log10 bandpower = 40-D
    (same PAIRS/BANDS/pipeline as tools/tusl_bip_test_oneshot.py / tusl_bip_dev.py);
  - pipeline: StandardScaler + SVC(C=3, gamma='scale', class_weight='balanced') — the
    reported tusl-f-e2-bipolar-final config; no retuning;
  - CV: StratifiedGroupKFold(5, shuffle, random_state=20261125) on segments, groups=patient;
    LOSO = leave-one-patient-out (38 folds).

Outputs: runs/exp-oof-full-20261125/tusl/results.json, results_loso.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from tusl_rf import BANDS, anns, edf_segments  # noqa: E402
from tusl_repeat_dev import bandpow  # noqa: E402

PAIRS = [(0, 2), (2, 4), (4, 6), (6, 8), (1, 3), (3, 5), (5, 7), (7, 9)]
CLASSES = ["bckg", "slow", "seiz"]
SEED = 20261125
OUT = ROOT / "runs/exp-oof-full-20261125/tusl"


def clf():
    return make_pipeline(StandardScaler(),
                         SVC(C=3.0, gamma="scale", class_weight="balanced",
                             probability=False))


def run_folds(F, y, groups, folds, n_folds, protocol):
    pred = np.empty(len(y), dtype=int)
    per_fold = []
    for k, (tr, te) in enumerate(folds):
        m = clf().fit(F[tr], y[tr])
        pred[te] = m.predict(F[te])
        n_cls = int(len(np.unique(y[te])))
        if n_cls < 2:
            # balanced accuracy is not defined for a single-class evaluation fold
            per_fold.append({
                "fold": k, "n_train": int(len(tr)), "n_test": int(len(te)),
                "n_test_patients": int(len(np.unique(groups[te]))),
                "n_test_classes": n_cls, "ba": None, "kappa": None,
                "note": "single-class test fold; BA undefined, excluded from mean/sd",
            })
            continue
        ba = float(balanced_accuracy_score(y[te], pred[te]))
        per_fold.append({
            "fold": k,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "n_test_patients": int(len(np.unique(groups[te]))),
            "n_test_classes": n_cls,
            "ba": ba,
            "kappa": float(cohen_kappa_score(y[te], pred[te])),
        })
    bas = [f["ba"] for f in per_fold if f["ba"] is not None]
    return {
        "protocol": protocol,
        "n_folds": n_folds,
        "n_valid_folds": len(bas),
        "n_single_class_folds": n_folds - len(bas),
        "balanced_accuracy_mean": float(np.mean(bas)),
        "balanced_accuracy_sd": float(np.std(bas, ddof=1)) if len(bas) > 1 else 0.0,
        "per_fold_ba": [f["ba"] for f in per_fold],
        "per_fold_ba_valid_only": bas,
        "per_fold": per_fold,
        "oof_ba": float(balanced_accuracy_score(y, pred)),
        "oof_kappa": float(cohen_kappa_score(y, pred)),
    }


def main() -> int:
    t0 = time.time()
    X, y, pat = edf_segments(anns())
    B = np.stack([X[:, a] - X[:, b] for a, b in PAIRS], axis=1)
    F = bandpow(B, BANDS).reshape(len(B), -1).astype(np.float64)
    groups = pat.astype(str)
    print(f"segments {F.shape} patients {len(np.unique(groups))} "
          f"classes {np.bincount(y).tolist()} {time.time()-t0:.0f}s", flush=True)

    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds5 = list(sgk.split(F, y, groups=groups))
    foldsl = list(LeaveOneGroupOut().split(F, y, groups=groups))
    r5 = run_folds(F, y, groups, folds5, 5, "full-5fold-grouped")
    print(f"5fold BA {r5['balanced_accuracy_mean']:.4f} ± "
          f"{r5['balanced_accuracy_sd']:.4f} {time.time()-t0:.0f}s", flush=True)
    rl = run_folds(F, y, groups, foldsl, len(foldsl), "loso")
    print(f"loso BA {rl['balanced_accuracy_mean']:.4f} ± "
          f"{rl['balanced_accuracy_sd']:.4f} {time.time()-t0:.0f}s", flush=True)

    common = {
        "dataset": "TUSL",
        "label": "full-data cross-validation; no held-out test; exploratory",
        "n_samples": int(len(y)),
        "n_samples_unit": "segment",
        "n_groups": int(len(np.unique(groups))),
        "grouping_key": "patient (EDF parent directory id, 38 patients; no patient crosses a fold)",
        "pipeline": "longitudinal bipolar 8 pairs x 5 bands log10 bandpower (40-D) + "
                    "StandardScaler + SVC(C=3, gamma='scale', class_weight='balanced')",
        "seed": SEED,
        "evaluation_unit": "segment (reported TUSL unit)",
        "data_source": "/home/argonaut/DataDisk/Epolepsy/TUSL/edf (299 segments / 38 patients)",
        "notes": (
            "Full-data CV over all 299 TUSL segments (100 the reported train+val plus the "
            "105-segment / 8-patient fixed test of exp203, plus one segment dropped by the "
            "shared loader). Pipeline identical to tools/tusl_bip_test_oneshot.py, aside "
            "from evaluating every segment out-of-fold instead of a one-shot test."
        ),
        "class_order": CLASSES,
        "elapsed_s": round(time.time() - t0, 1),
    }
    res5 = dict(common, **r5, elapsed_s=common["elapsed_s"])
    resl = dict(common, **rl, elapsed_s=common["elapsed_s"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res5, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")
    (OUT / "results_loso.json").write_text(json.dumps(resl, ensure_ascii=False, indent=1) + "\n",
                                           encoding="utf-8")
    print(json.dumps({"5fold": r5["balanced_accuracy_mean"],
                      "5fold_sd": r5["balanced_accuracy_sd"],
                      "loso": rl["balanced_accuracy_mean"],
                      "loso_sd": rl["balanced_accuracy_sd"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
