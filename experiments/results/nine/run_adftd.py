#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_adftd.py — ADFTD 2-class (A vs C, 65 subjects) LOSO, subject-level predictions.

Identical pipeline/splits to the `two_class.ref.loso` result of
tools/adftd_spatial_dev.py (runs/exp219-adftd-spatial-20261117, reported .8099):
1 s / 256 Hz; 5-band log bandpower; within-subject z(95) (+) raw mean(95) = 190-D;
logreg(C=1, balanced); LOSO over the 65 subjects that are A or C (36 A / 29 C).
Only the ref spatial mode and the 2-class LOSO branch are run.

Output: runs/exp-metrics-full-20261126/adftd/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import save_dataset  # noqa: E402
from adftd_rf import subjects  # noqa: E402
from adftd_spatial_dev import clf, load_feats  # noqa: E402

CLASSES = [0, 1]
NAMES = ["C", "A"]


def main() -> int:
    t0 = time.time()
    items = subjects()
    ys = np.array([it["group"] for it in items])
    X = np.stack([load_feats(it["path"], "ref") for it in items])
    print(f"features {X.shape} {time.time()-t0:.0f}s", flush=True)
    sub = np.isin(ys, [0, 1])
    y2 = (ys[sub] == 1).astype(int)
    items2 = [it for it, keep in zip(items, sub) if keep]
    X2 = X[sub]
    print(f"2-class subjects {len(y2)} C/A {int((y2==0).sum())}/{int((y2==1).sum())}",
          flush=True)

    pred = np.empty(len(y2), dtype=int)
    prob = np.zeros((len(y2), 2))
    fold_of = np.zeros(len(y2), dtype=int)
    for i in range(len(y2)):
        m = np.arange(len(y2)) != i
        fitted = clf().fit(X2[m], y2[m])
        prob[i] = fitted.predict_proba(X2[i:i + 1])[0]
        pred[i] = int(fitted.predict(X2[i:i + 1])[0])
        fold_of[i] = i
        if (i + 1) % 10 == 0:
            print(f"{i+1}/{len(y2)} {time.time()-t0:.0f}s", flush=True)

    ba = float(balanced_accuracy_score(y2, pred))
    print("LOSO BA", ba, flush=True)
    save_dataset(
        "adftd", groups=[it["sid"] for it in items2], y_true=y2, y_pred=pred, prob=prob,
        class_order=CLASSES, class_names=NAMES, fold=fold_of,
        trial_id=[f"adftd#{it['sid']}" for it in items2],
        meta={
            "protocol": "65-subject 2-class A/C LOSO",
            "report_value": 0.8099,
            "pipeline": ("1 s / 256 Hz; 5-band log bandpower; within-subject z(95) (+) "
                         "raw mean(95); logreg(C=1, balanced); ref spatial mode"),
            "probability_note": ("logreg predict_proba saved for AUC/ECE; predictions and "
                                 "BA are unchanged"),
            "n_subjects": int(len(y2)),
            "splitter": "leave-one-subject-out over 65 A/C subjects",
            "source": ("re-run of tools/adftd_spatial_dev.py two_class.ref.loso branch "
                       "with prediction dump"),
        })
    print(json.dumps({"ba": ba, "elapsed_s": round(time.time() - t0, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
