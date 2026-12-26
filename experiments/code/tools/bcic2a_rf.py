#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bcic2a_rf.py — BCIC-IV-2a（4 类 MI）的 R / F 两臂。

数据：`/home/argonaut/DataDisk/Action/BNCI2014_001/`（X.npy 5184×22×1001 @250 Hz，
labels.npy 4 类，meta.csv subject/session）。9 被试 ×2 session ×288 trial。

评估：**nested LOSO**（9 折；外层留一被试；内层在 8 个训练被试上按被试分组 4 折选 plan），
R 规则不训练、F 只在内层选；外层被试只评估一次。

R（运动想象先验）：
  - mu/beta 的 C4−C3 侧化：left = 负，right = 正；
  - 中线 Cz/CPz 相对两侧的降低：feet；
  - tongue 用双侧 mu/beta 的“非侧化”残差。
  仅用先验方向，无标签训练。

F（frozen plans）：
  bp110+lda / bp110+logreg / rel110+logreg / stats+lda / csp_mu+lda。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from primitives import bandpass_epochs, csp_fit, csp_transform  # noqa: E402

BASE = Path("/home/argonaut/DataDisk/Action/BNCI2014_001")
FS = 250.0
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
# 22 导顺序（BCIC-IV-2a：Fz + 21 个两侧/中线导）
CH = ["Fz", "FC3", "FC1", "FC2", "FC4", "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
      "CP3", "CP1", "CP2", "CP4", "P1", "Pz", "P2", "PO7", "PO3", "PO4"]
C3, C4, CZ, CP3, CP4 = 6, 10, 8, 12, 15
PAIRS = [(1, 4), (6, 10), (7, 9), (12, 15)]


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = np.load(BASE / "X.npy").astype(np.float32)
    y = np.load(BASE / "labels.npy")
    with open(BASE / "meta.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    subj = np.asarray([int(r["subject"]) for r in rows])
    classes = sorted(set(y.tolist()))
    y = np.asarray([classes.index(v) for v in y])
    return X, y, subj


def bandpower_trials(X: np.ndarray) -> np.ndarray:
    out = np.empty((len(X), len(BANDS), X.shape[1]), dtype=np.float32)
    for i in range(len(X)):
        f, p = welch(X[i], fs=FS, nperseg=256, noverlap=128, axis=-1)
        for b, (lo, hi) in enumerate(BANDS):
            out[i, b] = np.log10(p[:, (f >= lo) & (f < hi)].mean(axis=-1) + 1e-12)
    return out


def bank(bp: np.ndarray) -> dict[str, np.ndarray]:
    rel = bp - bp.mean(axis=1, keepdims=True)
    stats = np.concatenate([bp.mean(axis=2), bp.std(axis=2), bp.min(axis=2), bp.max(axis=2),
                            np.abs(bp[:, :, [l for l, _ in PAIRS]] - bp[:, :, [r for _, r in PAIRS]]).max(axis=2)], axis=1)
    return {"bp110": bp.reshape(len(bp), -1), "rel110": rel.reshape(len(bp), -1),
            "stats": stats}


def make_clf(kind):
    if kind == "lda":
        return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


def csp_feats(mu: np.ndarray, tr: np.ndarray, te: np.ndarray, y: np.ndarray, classes=range(4)):
    cols_tr, cols_te = [], []
    for c in classes:
        W = csp_fit(mu[tr], (y[tr] == c).astype(int), n_components=1)
        cols_tr.append(csp_transform(mu[tr], W)); cols_te.append(csp_transform(mu[te], W))
    return np.concatenate(cols_tr, axis=1), np.concatenate(cols_te, axis=1)


def r_scores(bp: np.ndarray) -> np.ndarray:
    li_mu = bp[:, 2, C4] - bp[:, 2, C3]
    li_be = bp[:, 3, C4] - bp[:, 3, C3]
    mid_mu = bp[:, 2, CZ] - bp[:, 2, [C3, C4, CP3, CP4]].mean(axis=1)
    mid_be = bp[:, 3, CZ] - bp[:, 3, [C3, C4, CP3, CP4]].mean(axis=1)
    # 注意 y 的类顺序是 sorted(labels) = [feet, left_hand, right_hand, tongue]
    return np.stack([-mid_mu - mid_be,          # feet
                     -li_mu - .5 * li_be,       # left_hand
                     li_mu + .5 * li_be,        # right_hand
                     -np.abs(li_mu) - np.abs(li_be)], axis=1)  # tongue


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="BCIC-IV-2a R/F")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    X, y, subj = load()
    bp = bandpower_trials(X)
    B = bank(bp)
    mu = bandpass_epochs(X.astype(np.float64), FS, (8.0, 13.0)).astype(np.float32)
    plans = ["bp110_lda", "bp110_logreg", "rel110_logreg", "stats_lda", "csp_mu_lda"]

    def fit_predict(plan, tr, te):
        if plan.startswith("csp"):
            Ftr, Fte = csp_feats(mu, tr, te, y)
            clf = make_clf("lda")
        else:
            key, kind = plan.rsplit("_", 1)
            Ftr, Fte = B[key][tr], B[key][te]
            clf = make_clf("lda" if kind == "lda" else "logreg")
        clf.fit(Ftr, y[tr])
        return clf.predict(Fte)

    # nested LOSO
    outer = sorted(set(subj.tolist()))
    pred = np.empty(len(y), dtype=int)
    chosen = {}
    for s in outer:
        tr = np.where(subj != s)[0]; te = np.where(subj == s)[0]
        inner = GroupKFold(n_splits=4)
        inner_scores = {}
        for plan in plans:
            bas = []
            for itr, iva in inner.split(tr, y[tr], subj[tr]):
                p = fit_predict(plan, tr[itr], tr[iva])
                bas.append(balanced_accuracy_score(y[tr[iva]], p))
            inner_scores[plan] = float(np.mean(bas))
        best = max(inner_scores, key=inner_scores.get)
        chosen[s] = {"plan": best, "inner_ba": inner_scores[best]}
        pred[te] = fit_predict(best, tr, te)
    # R
    R = r_scores(bp)
    r_pred = R.argmax(axis=1)
    out = {
        "schema": "bcic2a_rf/v1",
        "data": {"n_trials": int(len(y)), "n_subjects": len(outer), "classes": ["feet", "left_hand", "right_hand", "tongue"], "chance": 0.25},
        "R": {"ba": float(balanced_accuracy_score(y, r_pred)),
              "kappa": float(cohen_kappa_score(y, r_pred)),
              "weighted_f1": float(f1_score(y, r_pred, average="weighted")),
              "per_subject": {str(s): float(balanced_accuracy_score(y[subj == s], r_pred[subj == s])) for s in outer}},
        "F": {"ba": float(balanced_accuracy_score(y, pred)),
              "kappa": float(cohen_kappa_score(y, pred)),
              "weighted_f1": float(f1_score(y, pred, average="weighted")),
              "per_subject": {str(s): float(balanced_accuracy_score(y[subj == s], pred[subj == s])) for s in outer},
              "chosen": chosen, "plans": plans},
        "protocol": "nested LOSO; inner 4-fold by subject for plan selection; outer test once",
    }
    p = Path(args.out); p.mkdir(parents=True, exist_ok=True)
    (p / "bcic2a_rf.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("R BA", out["R"]["ba"], "F BA", out["F"]["ba"])
    print("chosen", {k: v["plan"] for k, v in chosen.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
