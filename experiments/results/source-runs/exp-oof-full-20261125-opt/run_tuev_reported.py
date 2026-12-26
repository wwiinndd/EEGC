#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_tuev_reported.py — TUEV full-data grouped 5-fold CV with the REPORTED pipeline.

Motivation: the task-book row for TUEV specified ExtraTrees(300) on the exp100 80-D cache,
while the reported TUEV values (.601 dev OOF / .5546 one-shot test) come from the
`morph224 (+) morph2` equal-weight logistic-regression pipeline (exp143/161/163 caches).
This script runs that actual reported pipeline on ALL TUEV data (official train 286 +
val 73 + test 158 files = 112,237 windows) with grouped 5-fold CV, so the comparison is
like-for-like.

Secondary (also reported, no cherry-picking):
  - ET300 on concat(morph224, morph2)  [paper Table F claims ExtraTrees 300 for TUEV]
  - base_small (.1 base128 / .45 morph224 / .45 morph2)  [reported secondary plan]

Grouping: train/val windows by patient prefix; official test windows by recording index
parsed from file name (`{class}_{rec}_a_{win}.edf`); official test has no patient key.

Output: runs/exp-oof-full-20261125-opt/tuev_reported/results.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs/exp143-tuev-biot-rewindow-20261114/features_biot5s.npz"
MORPH = ROOT / "runs/exp161-tuev-morph5s-20261114/morph5s.npz"
MORPH2 = ROOT / "runs/exp163-tuev-morph2-20261114/morph2.npz"
OUT = ROOT / "runs/exp-oof-full-20261125-opt/tuev_reported"
SEED = 20261125
CLASSES = np.array([1, 2, 3, 4, 5, 6])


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
    Xbase = np.concatenate([d["X_bp80"], d["X_se16"], d["X_slope16"], d["X_tot16"]],
                           axis=1)
    Xm, m_off = align(MORPH, "X_morph")
    Xm2, m2_off = align(MORPH2, "X_morph2")
    # remap morph rows into exp143 file order
    Xm_al = np.zeros((len(y), Xm.shape[1]), dtype=np.float32)
    Xm2_al = np.zeros((len(y), Xm2.shape[1]), dtype=np.float32)
    for i, name in enumerate(fnames):
        rows = np.where(fidx == i)[0]
        Xm_al[rows] = Xm[m_off[name]:m_off[name] + len(rows)]
        Xm2_al[rows] = Xm2[m2_off[name]:m2_off[name] + len(rows)]
    groups = np.empty(len(y), dtype=object)
    for i, name in enumerate(fnames):
        rows = np.where(fidx == i)[0]
        if fspl[i] == "test":
            g = "rec:" + name.split("_")[1]
        else:
            g = "pat:" + fpref[i]
        groups[rows] = g
    groups = groups.astype(str)
    print(f"windows {len(y)} files {len(fnames)} groups {len(np.unique(groups))} "
          f"splits {dict(zip(*np.unique(fspl, return_counts=True)))} "
          f"{time.time()-t0:.0f}s", flush=True)

    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(sgk.split(Xbase, y, groups=groups))

    def evaluate(name, fit_predict):
        prob = np.zeros((len(y), 6))
        per_fold = []
        for k, (tr, te) in enumerate(folds):
            prob[te] = fit_predict(tr, te)
            pred = CLASSES[prob[te].argmax(1)]
            per_fold.append({
                "fold": k, "n_test_windows": int(len(te)),
                "n_test_groups": int(len(np.unique(groups[te]))),
                "ba": float(balanced_accuracy_score(y[te], pred)),
                "kappa": float(cohen_kappa_score(y[te], pred)),
            })
            print(f"  {name} fold{k} BA {per_fold[-1]['ba']:.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
        bas = [f["ba"] for f in per_fold]
        pred_all = CLASSES[prob.argmax(1)]
        return {
            "variant": name,
            "n_folds": 5,
            "per_fold": per_fold,
            "per_fold_ba": bas,
            "balanced_accuracy_mean": float(np.mean(bas)),
            "balanced_accuracy_sd": float(np.std(bas, ddof=1)),
            "oof_ba": float(balanced_accuracy_score(y, pred_all)),
            "oof_kappa": float(cohen_kappa_score(y, pred_all)),
        }

    def probs_reported(tr, te):
        p224 = clf().fit(Xm_al[tr], y[tr]).predict_proba(Xm_al[te])
        p2 = clf().fit(Xm2_al[tr], y[tr]).predict_proba(Xm2_al[te])
        return 0.5 * p224 + 0.5 * p2

    def probs_base_small(tr, te):
        pb = clf().fit(Xbase[tr], y[tr]).predict_proba(Xbase[te])
        p224 = clf().fit(Xm_al[tr], y[tr]).predict_proba(Xm_al[te])
        p2 = clf().fit(Xm2_al[tr], y[tr]).predict_proba(Xm2_al[te])
        return 0.1 * pb + 0.45 * p224 + 0.45 * p2

    def probs_et(tr, te):
        X = np.concatenate([Xm_al, Xm2_al], axis=1)
        m = ExtraTreesClassifier(n_estimators=300, max_features="sqrt",
                                 min_samples_leaf=2,
                                 class_weight="balanced_subsample",
                                 n_jobs=-1, random_state=20261114)
        m.fit(X[tr], y[tr])
        return m.predict_proba(X[te])

    res = {
        "dataset": "TUEV",
        "protocol": "full-5fold-grouped",
        "label": "full-data cross-validation; no held-out test; exploratory",
        "n_samples": int(len(y)),
        "n_samples_unit": "window",
        "n_files": int(len(fnames)),
        "n_groups": int(len(np.unique(groups))),
        "n_groups_detail": {
            "train_val_patient_prefixes": int(len(set(fpref[fspl != "test"]))),
            "test_recordings": int(len({n.split("_")[1] for n in fnames[fspl == "test"]})),
        },
        "n_folds": 5,
        "grouping_key": ("train/val: patient prefix; official test: recording index from "
                         "file name (test set has no patient key)"),
        "seed": SEED,
        "evaluation_unit": "window",
        "main_pipeline": ("morph224 (+) morph2 equal-weight probability average; each arm "
                          "StandardScaler + LogisticRegression(C=0.5, balanced); this IS the "
                          "reported TUEV pipeline (tuev-f-e2-final / dev-anchor)"),
        "variants": {},
        "data_sources": [str(BASE.relative_to(ROOT)), str(MORPH.relative_to(ROOT)),
                         str(MORPH2.relative_to(ROOT))],
        "notes": (
            "Reported pipeline re-run on ALL TUEV files (train 286 + val 73 + test 158). "
            "This is the apples-to-apples full-data CV counterpart of the reported .6011 dev "
            "OOF and .5546 one-shot test; the earlier experiment run used the task-book's "
            "ExtraTrees(300)+80-D row, which is a different pipeline."
        ),
    }
    res["variants"]["reported_morph224_plus_morph2"] = evaluate(
        "reported_morph224_plus_morph2", probs_reported)
    res["main"] = res["variants"]["reported_morph224_plus_morph2"]
    res["variants"]["base_small_0.1_0.45_0.45"] = evaluate(
        "base_small_0.1_0.45_0.45", probs_base_small)
    res["variants"]["et300_morph224_plus_morph2"] = evaluate(
        "et300_morph224_plus_morph2", probs_et)
    res["elapsed_s"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")
    print(json.dumps({k: {"mean": v["balanced_accuracy_mean"],
                          "sd": v["balanced_accuracy_sd"],
                          "oof": v["oof_ba"]}
                      for k, v in res["variants"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
