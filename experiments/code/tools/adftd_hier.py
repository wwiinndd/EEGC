#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""adftd_hier.py — ADFTD 分层二分类：C vs A/F，再 A vs F。

只用 train（与 EXP-076 相同的分层 70/30 划分）做 plan/threshold 选择；
test 只跑一次。R：第一步慢化/alpha；第二步不对称。F：bandpower/rel/stats。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.adftd_rf import subjects, read_feats, bank, PAIRS, GROUP  # noqa: E402


def clf(kind):
    if kind == "lda":
        return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


def file_mean(F):
    return F.mean(axis=0)  # (5,19)


def r_scores(f):
    slow = f[:, 0:2, :].mean(axis=(1, 2))
    alpha = f[:, 2, :].mean(axis=1)
    asym = np.abs(f[:, :, [l for l, _ in PAIRS]] - f[:, :, [r for _, r in PAIRS]]).max(axis=2).mean(axis=1)
    return slow, alpha, asym


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args(argv)
    items = subjects()
    train, test = [], []
    for g in sorted(GROUP.values()):
        gs = sorted([it for it in items if it["group"] == g], key=lambda x: x["sid"])
        k = max(1, int(round(len(gs) * 0.7)))
        train += gs[:k]; test += gs[k:]
    data = {it["sid"]: read_feats(it["path"]) for it in items}
    tr = [{"g": it["group"], "F": data[it["sid"]], "sid": it["sid"]} for it in train]
    te = [{"g": it["group"], "F": data[it["sid"]], "sid": it["sid"]} for it in test]

    def stack(ds):
        X = np.concatenate([d["F"] for d in ds]); y = np.concatenate([[d["g"]] * len(d["F"]) for d in ds])
        g = np.concatenate([[d["sid"]] * len(d["F"]) for d in ds])
        return X, y, g

    Xtr, gtr, subtr = stack(tr); Xte, gte, subte = stack(te)
    btr, bte = bank(Xtr), bank(Xte)
    plans = ["bp95_lda", "bp95_logreg", "rel95_logreg", "stats_lda"]

    def fit_plan(plan, tr_idx, te_idx, ybin):
        key, kind = plan.rsplit("_", 1)
        m = clf(kind); m.fit(btr[key][tr_idx], ybin[tr_idx])
        return m.predict_proba(btr[key][te_idx])[:, 1]

    # Stage 1: C(=0) vs A/F(=1)
    y1 = np.isin(gtr, [GROUP["A"], GROUP["F"]]).astype(int)
    y1te = np.isin(gte, [GROUP["A"], GROUP["F"]]).astype(int)
    gkf = GroupKFold(n_splits=4)
    rows = []
    for p in plans:
        bas = []
        for a, b in gkf.split(btr[p.rsplit("_", 1)[0]], y1, subtr):
            pred = (fit_plan(p, a, b, y1) >= .5).astype(int)
            bas.append(balanced_accuracy_score(y1[b], pred))
        rows.append({"plan": p, "cv_ba": float(np.mean(bas))})
    best1 = max(rows, key=lambda r: r["cv_ba"])
    p1 = fit_plan(best1["plan"], np.arange(len(y1)), np.arange(len(y1te)), y1)  # placeholder
    # Refit correctly on all train, predict test
    key, kind = best1["plan"].rsplit("_", 1)
    m1 = clf(kind); m1.fit(btr[key], y1); prob1 = m1.predict_proba(bte[key])[:, 1]
    pred1 = (prob1 >= .5).astype(int)

    # Stage 2: among A/F only, A=0 vs F=1
    mask_tr = np.isin(gtr, [GROUP["A"], GROUP["F"]]); mask_te = np.isin(gte, [GROUP["A"], GROUP["F"]])
    y2 = (gtr[mask_tr] == GROUP["F"]).astype(int); y2te = (gte[mask_te] == GROUP["F"]).astype(int)
    rows2 = []
    for p in plans:
        key, kind = p.rsplit("_", 1)
        bas = []
        for a, b in gkf.split(btr[key][mask_tr], y2, subtr[mask_tr]):
            m = clf(kind); m.fit(btr[key][mask_tr][a], y2[a])
            pred = (m.predict_proba(btr[key][mask_tr][b])[:, 1] >= .5).astype(int)
            bas.append(balanced_accuracy_score(y2[b], pred))
        rows2.append({"plan": p, "cv_ba": float(np.mean(bas))})
    best2 = max(rows2, key=lambda r: r["cv_ba"])
    key2, kind2 = best2["plan"].rsplit("_", 1)
    m2 = clf(kind2); m2.fit(btr[key2][mask_tr], y2); prob2_all = m2.predict_proba(bte[key2])[:, 1]; prob2 = prob2_all[mask_te]
    pred2 = (prob2 >= .5).astype(int)

    # combine to 3-class file-level (mean prob per file)
    def agg(recs, prob):
        by = {}
        for r, p in zip(recs, prob): by.setdefault(r, []).append(p)
        return {r: float(np.mean(v)) for r, v in by.items()}
    a1 = agg(subte, prob1); a2 = agg(subte, prob2_all)
    y3 = []
    for d in te:
        y3.append(d["g"])
    pred3 = []
    for d in te:
        sid = d["sid"]
        if a1[sid] < .5: pred3.append(GROUP["C"])
        else: pred3.append(GROUP["F"] if a2[sid] >= .5 else GROUP["A"])
    F = {"stage1": {"plans": rows, "selected": best1, "test_ba": float(balanced_accuracy_score(y1te, pred1)),
                    "test_auc": float(roc_auc_score(y1te, prob1))},
         "stage2": {"plans": rows2, "selected": best2, "test_ba": float(balanced_accuracy_score(y2te, pred2)),
                    "test_auc": float(roc_auc_score(y2te, prob2))},
         "combined": {"ba": float(balanced_accuracy_score(y3, pred3)),
                      "kappa": float(cohen_kappa_score(y3, pred3)),
                      "weighted_f1": float(f1_score(y3, pred3, average="weighted"))}}

    # R: score1 = z(slow) - z(alpha) + .5 z(asym); threshold train files
    ftr = np.array([file_mean(d["F"]) for d in tr]); fte = np.array([file_mean(d["F"]) for d in te])
    s_tr, a_tr, as_tr = r_scores(ftr); s_te, a_te, as_te = r_scores(fte)
    z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
    rscore = z(s_tr) - z(a_tr) + .5 * z(as_tr)
    y1f = np.isin([d["g"] for d in tr], [GROUP["A"], GROUP["F"]]).astype(int)
    cand = np.linspace(rscore.min(), rscore.max(), 51)
    t = max(((th, balanced_accuracy_score(y1f, (rscore >= th).astype(int))) for th in cand), key=lambda x: x[1])[0]
    r_pred1 = (z(s_te) - z(a_te) + .5 * z(as_te) >= t).astype(int)
    # stage2 R: asym score
    rscore2 = z(as_tr)[y1f == 1]
    y2f = np.array([d["g"] for d in tr])[y1f == 1] == GROUP["F"]
    cand2 = np.linspace(rscore2.min(), rscore2.max(), 51)
    t2 = max(((th, balanced_accuracy_score(y2f, (rscore2 >= th).astype(int))) for th in cand2), key=lambda x: x[1])[0]
    te_af = np.array([d["g"] for d in te]) != GROUP["C"]
    r_pred2 = (z(as_te)[te_af] >= t2).astype(int)
    y1_te_files = np.isin([d["g"] for d in te], [GROUP["A"], GROUP["F"]]).astype(int)
    y2_te_files = (np.array([d["g"] for d in te if d["g"] != GROUP["C"]]) == GROUP["F"]).astype(int)
    R = {"stage1_ba": float(balanced_accuracy_score(y1_te_files, r_pred1)),
         "stage2_ba": float(balanced_accuracy_score(y2_te_files, r_pred2))}
    # 特化：R 做 Stage1（正常 vs 异常），F 做 Stage2（A vs F）
    hybrid_pred = []
    for i, d in enumerate(te):
        if r_pred1[i] == 0:
            hybrid_pred.append(GROUP["C"])
        else:
            hybrid_pred.append(GROUP["F"] if a2[d["sid"]] >= .5 else GROUP["A"])
    H = {"ba": float(balanced_accuracy_score(y3, hybrid_pred)),
         "kappa": float(cohen_kappa_score(y3, hybrid_pred)),
         "weighted_f1": float(f1_score(y3, hybrid_pred, average="weighted")),
         "note": "R Stage1 + F Stage2"}
    out = {"schema": "adftd_hier/v2", "split": {"train": len(train), "test": len(test)},
           "R": R, "F": F, "hybrid": H,
           "note": "hierarchical C vs A/F then A vs F; selection train-only; test once"}
    p = Path(args.out); p.mkdir(parents=True, exist_ok=True)
    (p / "adftd_hier.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"R": R, "F": F}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
