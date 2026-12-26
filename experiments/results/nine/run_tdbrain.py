#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_tdbrain.py — TDBrain 口径 A (MDD vs HEALTHY) fixed 70/30 eval, subject-level.

Identical pipeline/split/selection to tools/tdbrain_models2.py (runs/exp109, EXP-100,
reported BA .8498): 5-band Riemannian tangent space + bandpower(130); plan/model chosen
on train OOF only; eval fit once on the 343 train subjects and predicted once for the
147 eval subjects.  Only the selected plan's eval predictions are written.

The plan selection loop (including the RNG consumption order) is copied verbatim from
tdbrain_models2.main so the selected plan and the eval numbers are identical.

Output: runs/exp-metrics-full-20261126/tdbrain/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import save_dataset  # noqa: E402
from tdbrain_models2 import TAN5, clf, met, plan_matrix, tune_binary  # noqa: E402

TAN = ROOT / "runs/exp108-tdbrain-tan-cache-20261113/tangent_folds.npz"
BP = ROOT / "runs/exp108-tdbrain-tan-cache-20261113/bp130.npz"
CLASSES = [0, 1]
NAMES = ["healthy", "MDD"]


def main() -> int:
    t0 = time.time()
    s = np.load(TAN)
    b = np.load(BP)
    y, ids, tr, te = s["y"], s["ids"], s["tr"], s["te"]
    bp = b["X"]
    assert (b["ids"] == ids).all() and (b["tr"] == tr).all()
    rng = np.random.default_rng(20261113)
    n_folds = int(s["n_folds"])
    kinds = ["logreg1", "logreg05", "lda_svd"]
    PLANS = ["bp130", "tan_raw", "tan5", "tan_raw_bp", "tan5_bp", "tan_all_bp"]
    oof = {(p, k): np.zeros((len(tr), 2)) for p in PLANS for k in kinds}
    for fi in range(n_folds):
        ia, ib = s[f"f{fi}_a"], s[f"f{fi}_b"]
        Ptr = plan_matrix(f"f{fi}_tr", s, bp[ia])
        Pva = plan_matrix(f"f{fi}_va", s, bp[ib])
        pos = {v: k for k, v in enumerate(tr)}
        loc_b = np.array([pos[v] for v in ib])
        for plan in PLANS:
            Xtr = bp[ia] if plan == "bp130" else Ptr[plan]
            Xva = bp[ib] if plan == "bp130" else Pva[plan]
            for kind in kinds:
                if plan == "bp130" and kind != "logreg1":
                    continue
                m = clf(kind)
                m.fit(Xtr, y[ia])
                oof[(plan, kind)][loc_b] = m.predict_proba(Xva)
        print("fold", fi + 1, "done", flush=True)

    results = {}
    for (plan, kind), o in oof.items():
        if plan == "bp130" and kind != "logreg1":
            continue
        base = balanced_accuracy_score(y[tr], o.argmax(1))
        ba_t, w, t = tune_binary(y[tr], o, rng)
        results[f"{plan}_{kind}"] = {"oof_ba": float(base), "oof_ba_tuned": float(ba_t),
                                     "w": float(w), "thr": float(t)}
    best = max(results, key=lambda k: results[k]["oof_ba_tuned"])
    print("selected by train OOF:", best, flush=True)

    s = np.load(TAN)
    bp = np.load(BP)["X"]
    plan, kind = best.rsplit("_", 1)
    Ptr = plan_matrix("full_tr", s, bp[tr])
    Pte = plan_matrix("full_te", s, bp[te])
    A = bp[tr] if plan == "bp130" else Ptr[plan]
    B = bp[te] if plan == "bp130" else Pte[plan]
    m = clf(kind).fit(A, y[tr])
    proba = m.predict_proba(B)
    pred = proba.argmax(1)
    ba = float(balanced_accuracy_score(y[te], pred))
    print("eval BA", ba, "AUC", float(roc_auc_score(y[te], proba[:, 1])), flush=True)

    save_dataset(
        "tdbrain", groups=[str(v) for v in ids[te]], y_true=y[te], y_pred=pred,
        prob=proba, class_order=CLASSES, class_names=NAMES,
        fold=np.ones(int(te.sum()), dtype=int),
        trial_id=[f"tdbrain#{v}" for v in ids[te]],
        meta={
            "protocol": "口径 A: MDD vs HEALTHY, fixed 70/30 eval (test once, development)",
            "report_value": 0.8498,
            "pipeline": (f"5-band Riemannian tangent space + bandpower(130); selected plan "
                         f"{best} (chosen on train OOF only)"),
            "selected_plan": best,
            "n_subjects": int(te.sum()),
            "frozen": True,
            "frozen_at": "2026-11-13T07:03:51Z",
            "source": ("re-executed final eval of tools/tdbrain_models2.py from the "
                       "frozen exp108 caches, with prediction dump"),
        })
    print(json.dumps({"selected": best, "ba": ba,
                      "report": 0.8498, "delta": ba - 0.8498,
                      "elapsed_s": round(time.time() - t0, 1)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
