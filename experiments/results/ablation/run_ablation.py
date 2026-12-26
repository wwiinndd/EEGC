#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ablation: knowledge-constrained space (K) vs generic space (G)
on SEED and TUSL. Five arms: K-selected, G-selected, Fixed, Random, Oracle.

Selection is done on inner grouped folds of the training set only; outer
test folds are used only for scoring (and for the Oracle upper bound).
"""
from __future__ import annotations
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score,
                             f1_score, recall_score, roc_auc_score)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SEED = 20261125
RNG = np.random.default_rng(SEED)


def make_clf(spec, standardize=False):
    kind = spec[0]
    if kind == "lda":
        est = LDA(solver="lsqr", shrinkage="auto")
    elif kind == "logreg":
        est = LogisticRegression(C=float(spec[1]), max_iter=2000,
                                 class_weight="balanced")
    elif kind == "svm":
        est = SVC(C=float(spec[1]), gamma="scale", class_weight="balanced")
    elif kind == "hgb":
        est = HistGradientBoostingClassifier(max_iter=int(spec[1]), random_state=0)
    elif kind == "et":
        est = ExtraTreesClassifier(n_estimators=int(spec[1]), random_state=0, n_jobs=1)
    else:
        raise KeyError(spec)
    return make_pipeline(StandardScaler(), est) if standardize else est


def scores_of(est, X):
    try:
        if hasattr(est, "predict_proba"):
            return np.asarray(est.predict_proba(X), dtype=np.float64)
    except Exception:
        pass
    try:
        if hasattr(est, "decision_function"):
            s = np.asarray(est.decision_function(X), dtype=np.float64)
            return s if s.ndim == 2 else s[:, None]
    except Exception:
        pass
    return None


def ece_toplabel(y_true, proba, n_bins=15):
    if proba is None or proba.ndim != 2:
        return None
    conf = proba.max(1)
    pred = proba.argmax(1)
    # map class indices to actual labels via sorted unique
    labels = np.unique(y_true)
    if len(labels) != proba.shape[1]:
        return None
    pred_lab = labels[pred]
    acc = (pred_lab == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf >= bins[i]) & (conf < bins[i + 1] if i < n_bins - 1 else conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def metric_block(y_true, y_pred, scores, classes, labels_present=None):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    if len(np.unique(y_true)) < 2:
        return None
    out = {
        "ba": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "recall": [float(x) for x in recall_score(
            y_true, y_pred, labels=classes, average=None, zero_division=0)],
    }
    auc = None
    if scores is not None and len(np.unique(y_true)) == len(classes):
        try:
            if scores.shape[1] == len(classes):
                auc = float(roc_auc_score(y_true, scores, multi_class="ovr",
                                          average="macro", labels=classes))
        except Exception:
            auc = None
    out["auc"] = auc
    out["ece"] = ece_toplabel(y_true, scores)
    return out


# ----------------------------- SEED -----------------------------
def run_seed(out):
    t0 = time.time()
    z = np.load(ROOT / "runs/exp-oof-full-20261125/seed/features_cache.npz", allow_pickle=True)
    F, y, subj, sess, trial = z["F"], z["y"], z["subj"], z["sess"], z["trial"]
    keys = list(zip(subj.tolist(), sess.tolist(), trial.tolist()))
    clip_keys = sorted(set(keys)); k2i = {k: i for i, k in enumerate(clip_keys)}
    clip_idx = [[] for _ in clip_keys]
    for i, k in enumerate(keys):
        clip_idx[k2i[k]].append(i)
    clip_idx = [np.asarray(v) for v in clip_idx]
    from collections import Counter
    y_c = np.array([Counter(y[ix]).most_common(1)[0][0] for ix in clip_idx])
    clip_subj = np.array([k[0] for k in clip_keys])
    classes = np.array(sorted(set(y_c.tolist())))

    def z_subj(Fm, groups):
        out_ = Fm.copy()
        for g in np.unique(groups):
            i = np.where(groups == g)[0]
            mu, sd = Fm[i].mean(0), Fm[i].std(0)
            out_[i] = (Fm[i] - mu) / np.where(sd < 1e-12, 1.0, sd)
        return out_

    Fs = z_subj(F, subj)
    Fss = z_subj(F, np.array([f"{a}|{b}" for a, b in zip(subj, sess)]))
    Xc = np.stack([Fs[ix].mean(0) for ix in clip_idx])
    Xsess = np.stack([Fss[ix].mean(0) for ix in clip_idx])
    Xms = np.concatenate([Xc, np.stack([Fs[ix].std(0) for ix in clip_idx])], axis=1)
    Xclipz = Xc.copy()
    for s in np.unique(clip_subj):
        i = np.where(clip_subj == s)[0]
        mu, sd = Xc[i].mean(0), Xc[i].std(0)
        Xclipz[i] = (Xc[i] - mu) / np.where(sd < 1e-12, 1.0, sd)
    MATS = {"Xc": Xc, "Xsess": Xsess, "Xms": Xms, "Xclipz": Xclipz}

    K = [
        {"id": "v0", "feature": "Xc", "clf": ("lda",)},
        {"id": "v1", "feature": "Xsess", "clf": ("lda",)},
        {"id": "v2", "feature": "Xms", "clf": ("lda",)},
        {"id": "v3", "feature": "seg", "agg": "clipmean", "clf": ("lda",)},
        {"id": "v4", "feature": "seg", "agg": "vote", "clf": ("lda",)},
        {"id": "v5", "feature": "ens", "clf": ("lda",)},
        {"id": "v6", "feature": "Xclipz", "clf": ("lda",)},
    ]
    G = list(K)
    for feat in ("Xc", "Xsess", "Xms", "Xclipz"):
        for clf in (("logreg", 1.0), ("logreg", 3.0), ("hgb", 100),
                    ("svm", 1.0), ("svm", 3.0)):
            G.append({"id": f"{feat}__{clf[0]}{clf[1] if len(clf) > 1 else ''}",
                      "feature": feat, "clf": clf})

    def fit_predict(plan, tr, te):
        X = MATS.get(plan["feature"])
        if plan["feature"] == "seg":
            seg = np.concatenate([clip_idx[c] for c in tr])
            est = make_clf(plan["clf"]).fit(Fs[seg], y[seg])
            if plan["agg"] == "clipmean":
                return est.predict(Xc[te]), scores_of(est, Xc[te])
            proba = np.stack([est.predict_proba(Fs[clip_idx[c]]).mean(0) for c in te])
        elif plan["feature"] == "ens":
            est0 = make_clf(plan["clf"]).fit(Xc[tr], y_c[tr])
            p0 = est0.predict_proba(Xc[te])
            seg = np.concatenate([clip_idx[c] for c in tr])
            est = make_clf(plan["clf"]).fit(Fs[seg], y[seg])
            p4 = np.stack([est.predict_proba(Fs[clip_idx[c]]).mean(0) for c in te])
            proba = 0.5 * p0 + 0.5 * p4
        else:
            est = make_clf(plan["clf"]).fit(X[tr], y_c[tr])
            return est.predict(X[te]), scores_of(est, X[te])
        return classes[proba.argmax(1)], proba

    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
        np.zeros(len(y_c)), y_c, groups=clip_subj))
    g_ids = [p["id"] for p in G]
    k_ids = [p["id"] for p in K]
    fixed_id = "Xc__logreg1.0"
    all_folds = []
    oof = {a: {"pred": np.empty(len(y_c), dtype=object),
               "scores": None} for a in ("K", "G", "Fixed")}
    t_sel = 0.0
    for fi, (tr, te) in enumerate(folds):
        ft = time.time()
        inner = list(StratifiedGroupKFold(n_splits=3, shuffle=True,
                                          random_state=100 + SEED).split(
            np.zeros(len(tr)), y_c[tr], groups=clip_subj[tr]))
        inner_ba, test_ba, test_m = {}, {}, {}
        preds = {}
        for plan in G:
            pid = plan["id"]
            vals = []
            for itr, ite in inner:
                p, _ = fit_predict(plan, tr[itr], tr[ite])
                if len(np.unique(y_c[tr[ite]])) >= 2:
                    vals.append(balanced_accuracy_score(y_c[tr[ite]], p))
            inner_ba[pid] = float(np.mean(vals)) if vals else -1.0
            p, s = fit_predict(plan, tr, te)
            preds[pid] = (p, s)
            m = metric_block(y_c[te], p, s, classes)
            test_m[pid] = m
            test_ba[pid] = m["ba"] if m else float("nan")
        k_best = max(k_ids, key=lambda i: inner_ba[i])
        g_best = max(g_ids, key=lambda i: inner_ba[i])
        best_test = np.nanmax(list(test_ba.values()))
        rank_k = 1 + int(np.sum(np.array([test_ba[i] for i in g_ids]) >
                                test_ba[k_best] + 1e-12))
        rank_g = 1 + int(np.sum(np.array([test_ba[i] for i in g_ids]) >
                                test_ba[g_best] + 1e-12))
        rho = None
        try:
            rho = float(spearmanr([inner_ba[i] for i in g_ids],
                                  [test_ba[i] for i in g_ids]).statistic)
        except Exception:
            pass
        for arm, pid in (("K", k_best), ("G", g_best), ("Fixed", fixed_id)):
            oof[arm]["pred"][te] = preds[pid][0]
        random_scores = {}
        for sd in range(5):
            rng = np.random.default_rng(SEED + sd)
            picks = rng.choice(g_ids, size=20, replace=False)
            random_scores[sd] = float(np.nanmean([test_ba[p] for p in picks]))
        all_folds.append({
            "fold": fi, "n_train": int(len(tr)), "n_test": int(len(te)),
            "K_best": k_best, "G_best": g_best,
            "K_inner": inner_ba[k_best], "G_inner": inner_ba[g_best],
            "K_test": test_m[k_best], "G_test": test_m[g_best],
            "Fixed_test": test_m[fixed_id],
            "oracle_test_ba": float(best_test), "K_rank": rank_k, "G_rank": rank_g,
            "spearman": rho, "random_seed_ba": random_scores,
            "inner_ba": inner_ba, "test_ba": test_ba,
        })
        t_sel += time.time() - ft
        print(f"SEED fold {fi}: K {k_best} {test_ba[k_best]:.4f} | G {g_best} "
              f"{test_ba[g_best]:.4f} | oracle {best_test:.4f} | "
              f"{time.time()-ft:.1f}s", flush=True)

    def pooled(arm):
        yt = y_c; yp = oof[arm]["pred"]
        m = metric_block(yt, yp, None, classes)
        return m

    def arm_summary(arm):
        bas = [f[f"{arm}_test"]["ba"] for f in all_folds if f[f"{arm}_test"]]
        return {"mean_ba": float(np.mean(bas)), "sd_ba": float(np.std(bas, ddof=1)),
                "oof": pooled(arm), "per_fold_ba": bas}

    res = {
        "dataset": "SEED", "protocol": "5-fold grouped by subject",
        "n_clips": int(len(y_c)), "n_subjects": int(len(set(clip_subj))),
        "n_plans_K": len(K), "n_plans_G": len(G),
        "K_ids": k_ids, "G_ids": g_ids,
        "arms": {
            "K": arm_summary("K"), "G": arm_summary("G"),
            "Fixed": arm_summary("Fixed"),
            "Random": {"mean_ba": float(np.mean([f["random_seed_ba"][s]
                                                for f in all_folds for s in range(5)])),
                       "sd_ba": float(np.std([f["random_seed_ba"][s]
                                              for f in all_folds for s in range(5)], ddof=1)),
                       "per_fold_seed_ba": [f["random_seed_ba"] for f in all_folds]},
            "Oracle": {"mean_ba": float(np.mean([f["oracle_test_ba"] for f in all_folds])),
                       "sd_ba": float(np.std([f["oracle_test_ba"] for f in all_folds], ddof=1)),
                       "per_fold_ba": [f["oracle_test_ba"] for f in all_folds]},
        },
        "folds": all_folds,
        "selection_time_s": round(t_sel, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return res


# ----------------------------- TUSL -----------------------------
def run_tusl(out):
    t0 = time.time()
    sys.path.insert(0, str(ROOT / "tools"))
    from tusl_rf import BANDS, anns, edf_segments
    from tusl_repeat_dev import bandpow
    X, y, pat = edf_segments(anns())
    PAIRS = [(0, 2), (2, 4), (4, 6), (6, 8), (1, 3), (3, 5), (5, 7), (7, 9)]
    B = np.stack([X[:, a] - X[:, b] for a, b in PAIRS], axis=1)
    Pb = bandpow(B, BANDS)  # (n,5,8)
    Pu = bandpow(X, BANDS)  # (n,5,19)
    names = ["delta", "theta", "alpha", "beta", "gamma"]
    MATS = {"bip_all": Pb.reshape(len(X), -1), "uni_all": Pu.reshape(len(X), -1)}
    for b, nm in enumerate(names):
        MATS[f"bip_{nm}"] = Pb[:, b, :]
        MATS[f"uni_{nm}"] = Pu[:, b, :]
    classes = np.array(sorted(set(y.tolist())))
    K = [{"id": f"{feat}__{clf[0]}{clf[1] if len(clf) > 1 else ''}", "feature": feat, "clf": clf}
         for feat in ("bip_all", "bip_delta", "bip_theta", "bip_alpha", "bip_beta", "bip_gamma")
         for clf in (("svm", 3.0), ("lda",), ("logreg", 1.0))]
    G = [{"id": f"{feat}__{clf[0]}{clf[1] if len(clf) > 1 else ''}", "feature": feat, "clf": clf}
         for feat in MATS for clf in (("svm", 3.0), ("lda",), ("logreg", 1.0),
                                      ("hgb", 100), ("et", 100))]
    fixed_id = "bip_all__logreg1.0"

    def fit_predict(plan, tr, te):
        Xm = MATS[plan["feature"]]
        est = make_clf(plan["clf"], standardize=True).fit(Xm[tr], y[tr])
        return est.predict(Xm[te]), scores_of(est, Xm[te])

    folds = list(LeaveOneGroupOut().split(np.zeros(len(y)), y, groups=pat.astype(str)))
    g_ids = [p["id"] for p in G]; k_ids = [p["id"] for p in K]
    all_folds = []
    oof = {a: {"pred": np.empty(len(y), dtype=int)} for a in ("K", "G", "Fixed")}
    valid_idx = []
    t_sel = 0.0
    for fi, (tr, te) in enumerate(folds):
        if len(np.unique(y[te])) < 2:
            all_folds.append({"fold": fi, "skipped": "single-class test"})
            continue
        ft = time.time()
        n_splits = min(3, len(np.unique(pat[tr])))
        inner = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                          random_state=100 + SEED).split(
            np.zeros(len(tr)), y[tr], groups=pat[tr]))
        inner_ba, test_ba, test_m, preds = {}, {}, {}, {}
        for plan in G:
            pid = plan["id"]
            vals = []
            for itr, ite in inner:
                if len(np.unique(y[tr[ite]])) < 2:
                    continue
                p, _ = fit_predict(plan, tr[itr], tr[ite])
                vals.append(balanced_accuracy_score(y[tr[ite]], p))
            inner_ba[pid] = float(np.mean(vals)) if vals else -1.0
            p, s = fit_predict(plan, tr, te)
            preds[pid] = p
            m = metric_block(y[te], p, s, classes)
            test_m[pid] = m
            test_ba[pid] = m["ba"] if m else float("nan")
        k_best = max(k_ids, key=lambda i: inner_ba[i])
        g_best = max(g_ids, key=lambda i: inner_ba[i])
        best_test = np.nanmax(list(test_ba.values()))
        arr = np.array([test_ba[i] for i in g_ids])
        rank_k = 1 + int(np.sum(arr > test_ba[k_best] + 1e-12))
        rank_g = 1 + int(np.sum(arr > test_ba[g_best] + 1e-12))
        rho = None
        try:
            rho = float(spearmanr([inner_ba[i] for i in g_ids],
                                  [test_ba[i] for i in g_ids]).statistic)
        except Exception:
            pass
        valid_idx.append(te)
        for arm, pid in (("K", k_best), ("G", g_best), ("Fixed", fixed_id)):
            oof[arm]["pred"][te] = preds[pid]
        random_scores = {}
        for sd in range(5):
            rng = np.random.default_rng(SEED + sd)
            picks = rng.choice(g_ids, size=20, replace=False)
            random_scores[sd] = float(np.nanmean([test_ba[p] for p in picks]))
        all_folds.append({
            "fold": fi, "n_train": int(len(tr)), "n_test": int(len(te)),
            "K_best": k_best, "G_best": g_best,
            "K_inner": inner_ba[k_best], "G_inner": inner_ba[g_best],
            "K_test": test_m[k_best], "G_test": test_m[g_best],
            "Fixed_test": test_m[fixed_id],
            "oracle_test_ba": float(best_test), "K_rank": rank_k, "G_rank": rank_g,
            "spearman": rho, "random_seed_ba": random_scores,
            "inner_ba": inner_ba, "test_ba": test_ba,
        })
        t_sel += time.time() - ft
        print(f"TUSL fold {fi}: K {k_best} {test_ba[k_best]:.4f} | G {g_best} "
              f"{test_ba[g_best]:.4f} | oracle {best_test:.4f} | "
              f"{time.time()-ft:.1f}s", flush=True)

    def pooled(arm):
        mask = np.zeros(len(y), dtype=bool)
        for te in valid_idx:
            mask[te] = True
        return metric_block(y[mask], oof[arm]["pred"][mask], None, classes)

    def arm_summary(arm):
        bas = [f[f"{arm}_test"]["ba"] for f in all_folds if "skipped" not in f and f[f"{arm}_test"]]
        return {"mean_ba": float(np.mean(bas)), "sd_ba": float(np.std(bas, ddof=1)),
                "oof": pooled(arm), "per_fold_ba": bas}

    res = {
        "dataset": "TUSL", "protocol": "LOSO by patient",
        "n_segments": int(len(y)), "n_patients": int(len(set(pat))),
        "n_plans_K": len(K), "n_plans_G": len(G),
        "K_ids": k_ids, "G_ids": g_ids,
        "arms": {
            "K": arm_summary("K"), "G": arm_summary("G"),
            "Fixed": arm_summary("Fixed"),
            "Random": {"mean_ba": float(np.mean([f["random_seed_ba"][s]
                                                for f in all_folds if "skipped" not in f
                                                for s in range(5)])),
                       "sd_ba": float(np.std([f["random_seed_ba"][s]
                                              for f in all_folds if "skipped" not in f
                                              for s in range(5)], ddof=1)),
                       "per_fold_seed_ba": [f["random_seed_ba"] for f in all_folds if "skipped" not in f]},
            "Oracle": {"mean_ba": float(np.mean([f["oracle_test_ba"] for f in all_folds if "skipped" not in f])),
                       "sd_ba": float(np.std([f["oracle_test_ba"] for f in all_folds if "skipped" not in f], ddof=1)),
                       "per_fold_ba": [f["oracle_test_ba"] for f in all_folds if "skipped" not in f]},
        },
        "folds": all_folds,
        "selection_time_s": round(t_sel, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["seed", "tusl", "both"], default="both")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    results = {}
    if a.dataset in ("seed", "both"):
        r = run_seed(out); results["SEED"] = r
        (out / "seed_ablation.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
        print("SEED done", flush=True)
    if a.dataset in ("tusl", "both"):
        r = run_tusl(out); results["TUSL"] = r
        (out / "tusl_ablation.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
        print("TUSL done", flush=True)
    (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    for ds, r in results.items():
        print(f"\n== {ds} ==")
        for arm, v in r["arms"].items():
            print(f"{arm}: BA {v.get('mean_ba', float('nan')):.4f} "
                  f"± {v.get('sd_ba', float('nan')):.4f}")


if __name__ == "__main__":
    main()
