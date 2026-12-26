#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_seed.py — SEED full-data grouped 5-fold OOF (v1 session-z), clip-level predictions.

Identical pipeline/splits to runs/exp-oof-full-20261125-opt/run_seed_opt.py variant
v1_fm_sessionz (which produced the reported .7911): 310-D log bandpower from the cached
features, per-subject x per-session transductive z (no target labels), clip feature mean,
LDA(lsqr, shrinkage=auto); StratifiedGroupKFold(5, seed 20261125) grouped by subject.

Output: runs/exp-metrics-full-20261126/seed/
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import save_dataset  # noqa: E402

CACHE = ROOT / "runs/exp-oof-full-20261125/seed/features_cache.npz"
SEED = 20261125
CLASS_NAMES = ["negative", "neutral", "positive"]
CLASSES = np.array([0, 1, 2])


def z_subj(Fm, groups):
    out = Fm.copy()
    for g in np.unique(groups):
        i = np.where(groups == g)[0]
        mu, sd = Fm[i].mean(0), Fm[i].std(0)
        out[i] = (Fm[i] - mu) / np.where(sd < 1e-12, 1.0, sd)
    return out


def ba(y_true, y_pred):
    return float(balanced_accuracy_score(y_true, y_pred))


def main() -> int:
    t0 = time.time()
    z = np.load(CACHE, allow_pickle=True)
    F, y, subj, sess, trial = z["F"], z["y"], z["subj"], z["sess"], z["trial"]
    keys = list(zip(subj.tolist(), sess.tolist(), trial.tolist()))
    clip_keys = sorted(set(keys))
    k2i = {k: i for i, k in enumerate(clip_keys)}
    clip_idx = [[] for _ in clip_keys]
    for i, k in enumerate(keys):
        clip_idx[k2i[k]].append(i)
    clip_idx = [np.asarray(v) for v in clip_idx]
    y_c_str = np.array([Counter(y[ix]).most_common(1)[0][0] for ix in clip_idx])
    name2int = {n: i for i, n in enumerate(CLASS_NAMES)}
    y_c = np.array([name2int[v] for v in y_c_str], dtype=int)
    clip_subj = np.array([k[0] for k in clip_keys])
    print(f"segments {F.shape} clips {len(clip_keys)} subjects {len(set(clip_subj))}",
          flush=True)

    Fss = z_subj(F, np.array([f"{a}|{b}" for a, b in zip(subj, sess)]))
    Xsess = np.stack([Fss[ix].mean(0) for ix in clip_idx])

    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(sgk.split(np.zeros(len(y_c)), y_c, groups=clip_subj))
    prob = np.zeros((len(y_c), 3))
    fold_of = np.zeros(len(y_c), dtype=int)
    per_fold = []
    for k, (tr, te) in enumerate(folds):
        m = LDA(solver="lsqr", shrinkage="auto").fit(Xsess[tr], y_c[tr])
        prob[te] = m.predict_proba(Xsess[te])
        fold_of[te] = k
        pred = CLASSES[prob[te].argmax(1)]
        per_fold.append(ba(y_c[te], pred))
        print(f"fold{k} BA {per_fold[-1]:.4f} {time.time()-t0:.0f}s", flush=True)

    pred_all = np.array([CLASSES[i] for i in prob.argmax(1)])
    save_dataset(
        "seed", groups=clip_subj, y_true=y_c, y_pred=pred_all, prob=prob,
        class_order=CLASSES, class_names=CLASS_NAMES, fold=fold_of,
        trial_id=[f"seed#{s}/s{se}/t{tr:02d}" for s, se, tr in clip_keys],
        meta={
            "protocol": "full-5fold-grouped; clip-level (feature_mean)",
            "report_value": 0.7911,
            "pipeline": ("310-D log bandpower + per-subject x per-session transductive z "
                         "(no target labels) + clip mean + LDA(lsqr, shrinkage=auto)"),
            "n_segments": int(len(y)),
            "n_clips": int(len(y_c)),
            "splitter": "StratifiedGroupKFold(5, shuffle=True, random_state=20261125), groups=subject",
            "source": ("re-run of runs/exp-oof-full-20261125-opt/run_seed_opt.py "
                       "v1_fm_sessionz with prediction dump"),
        })
    print(json.dumps({"per_fold_ba": per_fold, "mean": float(np.mean(per_fold)),
                      "pooled": ba(y_c, pred_all),
                      "elapsed_s": round(time.time() - t0, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
