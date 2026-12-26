#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_seed_opt.py — SEED full-data CV: diagnosis + pre-declared normalization/aggregation
variants + nested selection (exploratory).

Baseline (task-book round): per-subject z + LDA on clip-mean features (feature_mean).
Diagnosis questions:
  (a) is .698 just the harder 15-subject population? -> G-dev-only (11 subjects) CV and
      per-subject BA on the full CV;
  (b) do pre-declared normalization/aggregation variants improve it?
Variants (all transductive, no target labels):
  v0 fm_clipmean    : per-subject z, LDA on clip means            [= reported E3 config]
  v1 fm_sessionz    : per-subject-session z, LDA on clip means
  v2 fm_meanstd     : per-subject z, LDA on [clip mean, clip std]
  v3 seg_lda_clipmean: per-subject z, LDA trained on all segments, predict clip mean
  v4 vote           : per-subject z, LDA on all segments, mean softmax per clip
  v5 ens_fm_vote    : 0.5 * v0 prob + 0.5 * v4 prob
  v6 fm_clipz       : per-subject z, then per-subject z of clip means, LDA on clip means
Protocols: 5-fold grouped by subject (seed 20261125) + LOSO. Nested 3-fold grouped
selection is run on the 5-fold protocol to get a selection-unbiased "optimized" number.

Output: runs/exp-oof-full-20261125-opt/seed_opt/results.json
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "runs/exp-oof-full-20261125/seed/features_cache.npz"
OUT = ROOT / "runs/exp-oof-full-20261125-opt/seed_opt"
SEED = 20261125
VARIANTS = ["v0_fm_clipmean", "v1_fm_sessionz", "v2_fm_meanstd",
            "v3_seg_lda_clipmean", "v4_vote", "v5_ens_fm_vote", "v6_fm_clipz"]


def ba(y_true, y_pred) -> float:
    return float(balanced_accuracy_score(y_true, y_pred))


def lda():
    return LDA(solver="lsqr", shrinkage="auto")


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
    y_c = np.array([Counter(y[ix]).most_common(1)[0][0] for ix in clip_idx])
    clip_subj = np.array([k[0] for k in clip_keys])
    clip_sess = np.array([k[1] for k in clip_keys])
    print(f"segments {F.shape} clips {len(clip_keys)} subjects {len(set(clip_subj))} "
          f"{time.time()-t0:.0f}s", flush=True)

    # ---- normalisations (transductive, no labels) ----
    def z_subj(Fm, groups):
        out = Fm.copy()
        for g in np.unique(groups):
            i = np.where(groups == g)[0]
            mu, sd = Fm[i].mean(0), Fm[i].std(0)
            out[i] = (Fm[i] - mu) / np.where(sd < 1e-12, 1.0, sd)
        return out

    Fs = z_subj(F, subj)                          # per-subject z
    Fss = z_subj(F, np.array([f"{a}|{b}" for a, b in zip(subj, sess)]))  # session z
    Xc = np.stack([Fs[ix].mean(0) for ix in clip_idx])
    Xsess = np.stack([Fss[ix].mean(0) for ix in clip_idx])
    Xms = np.concatenate([Xc, np.stack([Fs[ix].std(0) for ix in clip_idx])], axis=1)
    Xclipz = Xc.copy()
    for s in np.unique(clip_subj):
        i = np.where(clip_subj == s)[0]
        mu, sd = Xc[i].mean(0), Xc[i].std(0)
        Xclipz[i] = (Xc[i] - mu) / np.where(sd < 1e-12, 1.0, sd)
    print(f"features ready {time.time()-t0:.0f}s", flush=True)

    def probs(fit_idx, pred_idx, variant):
        """fit on clips fit_idx, return (n_pred, 3) probabilities."""
        if variant == "v0_fm_clipmean":
            return lda().fit(Xc[fit_idx], y_c[fit_idx]).predict_proba(Xc[pred_idx])
        if variant == "v1_fm_sessionz":
            return lda().fit(Xsess[fit_idx], y_c[fit_idx]).predict_proba(Xsess[pred_idx])
        if variant == "v2_fm_meanstd":
            return lda().fit(Xms[fit_idx], y_c[fit_idx]).predict_proba(Xms[pred_idx])
        if variant == "v6_fm_clipz":
            return lda().fit(Xclipz[fit_idx], y_c[fit_idx]).predict_proba(Xclipz[pred_idx])
        seg_fit = np.concatenate([clip_idx[c] for c in fit_idx])
        clf = lda().fit(Fs[seg_fit], y[seg_fit])
        if variant == "v3_seg_lda_clipmean":
            return clf.predict_proba(Xc[pred_idx])
        if variant == "v4_vote":
            return np.stack([clf.predict_proba(Fs[ix]).mean(0) for ix in
                             [clip_idx[c] for c in pred_idx]])
        if variant == "v5_ens_fm_vote":
            p0 = lda().fit(Xc[fit_idx], y_c[fit_idx]).predict_proba(Xc[pred_idx])
            p4 = np.stack([clf.predict_proba(Fs[ix]).mean(0) for ix in
                           [clip_idx[c] for c in pred_idx]])
            return 0.5 * p0 + 0.5 * p4
        raise KeyError(variant)

    classes = np.array(sorted(set(y_c.tolist())))

    def run_protocol(folds, name):
        out = {}
        for v in VARIANTS:
            pred = np.empty(len(y_c), dtype=object)
            per_fold = []
            for tr, te in folds:
                p = probs(tr, te, v)
                pred[te] = classes[p.argmax(1)]
                per_fold.append(ba(y_c[te], pred[te]))
            out[v] = {
                "per_fold_ba": [float(x) for x in per_fold],
                "mean": float(np.mean(per_fold)),
                "sd": float(np.std(per_fold, ddof=1)),
                "oof_ba": ba(y_c, pred),
            }
            print(f"{name} {v}: {out[v]['mean']:.4f} ± {out[v]['sd']:.4f} "
                  f"(oof {out[v]['oof_ba']:.4f}) {time.time()-t0:.0f}s", flush=True)
        return out

    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds5 = list(sgk.split(np.zeros(len(y_c)), y_c, groups=clip_subj))
    foldsl = list(LeaveOneGroupOut().split(np.zeros(len(y_c)), y_c, groups=clip_subj))
    r5 = run_protocol(folds5, "5fold")
    rl = run_protocol(foldsl, "loso")

    # ---- diagnostics: per-subject BA (v0 OOF) and G-dev-only CV ----
    pred0 = np.empty(len(y_c), dtype=object)
    for tr, te in folds5:
        pred0[te] = classes[probs(tr, te, "v0_fm_clipmean").argmax(1)]
    per_subj = {}
    for s in sorted(set(clip_subj.tolist())):
        i = np.where(clip_subj == s)[0]
        per_subj[s] = {"n_clips": int(len(i)), "ba": ba(y_c[i], pred0[i])}
    import json as _json
    dev_subj = {r["subject_id"] for r in _json.load(
        open(ROOT / "data/subsets/dev-seed-3000-s11.json"))["records"]}
    etest_subj = {r["subject_id"] for r in _json.load(
        open(ROOT / "data/subsets/eval-seed-3000-s4.json"))["records"]}
    dev_idx = np.where(np.isin(clip_subj, list(dev_subj)))[0]
    es_idx = np.where(np.isin(clip_subj, list(etest_subj)))[0]
    print(f"per-subject: dev mean {np.mean([per_subj[s]['ba'] for s in sorted(dev_subj)]):.4f} "
          f"eval mean {np.mean([per_subj[s]['ba'] for s in sorted(etest_subj)]):.4f}", flush=True)
    # G-dev-only 5-fold CV (11 subjects), same protocol/seed
    sgk_dev = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds_dev = list(sgk_dev.split(np.zeros(len(dev_idx)), y_c[dev_idx],
                                   groups=clip_subj[dev_idx]))
    dev_pred = np.empty(len(dev_idx), dtype=object)
    for tr, te in folds_dev:
        p = probs(dev_idx[tr], dev_idx[te], "v0_fm_clipmean")
        dev_pred[te] = classes[p.argmax(1)]
    dev_only = {"n_clips": int(len(dev_idx)), "n_subjects": 11,
                "oof_ba": ba(y_c[dev_idx], dev_pred),
                "per_fold_ba": [ba(y_c[dev_idx[te]], dev_pred[te]) for _, te in folds_dev]}
    dev_only["mean"] = float(np.mean(dev_only["per_fold_ba"]))
    dev_only["sd"] = float(np.std(dev_only["per_fold_ba"], ddof=1))
    print(f"G-dev-only 5fold v0: {dev_only['mean']:.4f} (oof {dev_only['oof_ba']:.4f})",
          flush=True)

    # ---- nested selection on the 5-fold protocol (honest "optimized" number) ----
    nested_pred = np.empty(len(y_c), dtype=object)
    nested_fold, chosen = [], []
    for k, (tr, te) in enumerate(folds5):
        inner = list(StratifiedGroupKFold(n_splits=3, shuffle=True,
                                          random_state=100 + SEED).split(
            np.zeros(len(tr)), y_c[tr], groups=clip_subj[tr]))
        scores = {}
        for v in VARIANTS:
            vals = []
            for itr, ite in inner:
                p = probs(tr[itr], tr[ite], v)
                vals.append(ba(y_c[tr[ite]], classes[p.argmax(1)]))
            scores[v] = float(np.mean(vals))
        best = max(scores.items(), key=lambda kv: kv[1])[0]
        chosen.append(best)
        p = probs(tr, te, best)
        nested_pred[te] = classes[p.argmax(1)]
        nested_fold.append(ba(y_c[te], nested_pred[te]))
        print(f"nested fold{k}: best {best} inner {scores[best]:.4f} outer "
              f"{nested_fold[-1]:.4f} {time.time()-t0:.0f}s", flush=True)
    nested = {"per_fold_ba": [float(x) for x in nested_fold],
              "mean": float(np.mean(nested_fold)),
              "sd": float(np.std(nested_fold, ddof=1)),
              "oof_ba": ba(y_c, nested_pred),
              "chosen": chosen}
    print(f"nested 5fold: {nested['mean']:.4f} (oof {nested['oof_ba']:.4f})", flush=True)

    # ---- multi-seed robustness for v0 vs v1 (5 seeds x 5-fold grouped) ----
    seeds = [20261125, 0, 1, 2, 3]
    multiseed = {}
    for v in ["v0_fm_clipmean", "v1_fm_sessionz"]:
        runs = []
        for sd in seeds:
            sgf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=sd)
            pp = np.empty(len(y_c), dtype=object)
            pba = []
            for tr, te in sgf.split(np.zeros(len(y_c)), y_c, groups=clip_subj):
                pb = probs(tr, te, v)
                pp[te] = classes[pb.argmax(1)]
                pba.append(ba(y_c[te], pp[te]))
            runs.append({"seed": sd, "mean": float(np.mean(pba)),
                         "sd": float(np.std(pba, ddof=1)), "oof_ba": ba(y_c, pp)})
        multiseed[v] = {
            "runs": runs,
            "mean_over_seeds": float(np.mean([r["mean"] for r in runs])),
            "sd_over_seeds": float(np.std([r["mean"] for r in runs], ddof=1)),
        }
        print(f"multiseed {v}: {multiseed[v]['mean_over_seeds']:.4f} ± "
              f"{multiseed[v]['sd_over_seeds']:.4f} {time.time()-t0:.0f}s", flush=True)

    # ---- per-subject BA for v0 vs v1 on the canonical 5-fold ----
    pred1 = np.empty(len(y_c), dtype=object)
    for tr, te in folds5:
        pred1[te] = classes[probs(tr, te, "v1_fm_sessionz").argmax(1)]
    per_subj_v = {}
    for s_ in sorted(set(clip_subj.tolist())):
        i = np.where(clip_subj == s_)[0]
        per_subj_v[s_] = {"n_clips": int(len(i)),
                          "v0_fm_clipmean": ba(y_c[i], pred0[i]),
                          "v1_fm_sessionz": ba(y_c[i], pred1[i])}

    res = {
        "dataset": "SEED",
        "protocol": "full-5fold-grouped",
        "label": "full-data cross-validation; no held-out test; exploratory",
        "n_samples": int(len(y)), "n_samples_unit": "segment",
        "n_clips": int(len(y_c)), "n_groups": int(len(set(clip_subj.tolist()))),
        "grouping_key": "subject (sub-01..sub-15)",
        "n_folds": 5, "loso_n_folds": 15, "seed": SEED,
        "evaluation_unit": "clip (trial) balanced accuracy",
        "baseline_from_task_round": {
            "variant": "v0_fm_clipmean",
            "balanced_accuracy_mean": json.load(open(
                ROOT / "runs/exp-oof-full-20261125/seed/results.json"
            ))["balanced_accuracy_mean"],
            "loso_mean": json.load(open(
                ROOT / "runs/exp-oof-full-20261125/seed/results_loso.json"
            ))["balanced_accuracy_mean"],
        },
        "note": ("All variants are transductive (no target labels), use the same 310-D "
                 "features / LDA(shrinkage=auto) family and the same subject-grouped "
                 "splits; they only change the normalisation or the aggregation. "
                 "Plain-variant table = all candidates, no cherry-picking. nested_5fold = "
                 "inner 3-fold grouped selection among the pre-declared variants, so it is "
                 "the selection-unbiased 'optimized' number. Still NOT a frozen test."),
        "fivefold": r5,
        "loso": rl,
        "diagnostics": {
            "per_subject_v0": per_subj,
            "dev_subjects_mean_ba": float(np.mean([per_subj[s]["ba"] for s in sorted(dev_subj)])),
            "etest_subjects_mean_ba": float(np.mean([per_subj[s]["ba"] for s in sorted(etest_subj)])),
            "gdev_only_5fold_v0": dev_only,
            "etest_subjects_only_v0_oof": ba(y_c[es_idx], pred0[es_idx]),
        },
        "nested_5fold": nested,
        "multiseed_5fold": multiseed,
        "per_subject_v0_vs_v1": per_subj_v,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")
    print(json.dumps({
        "5fold": {v: [round(r5[v]["mean"], 4), round(r5[v]["sd"], 4)] for v in VARIANTS},
        "loso": {v: [round(rl[v]["mean"], 4), round(rl[v]["sd"], 4)] for v in VARIANTS},
        "nested_5fold": [round(nested["mean"], 4), round(nested["sd"], 4),
                         nested["oof_ba"], nested["chosen"]],
        "dev_only": round(dev_only["mean"], 4),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
