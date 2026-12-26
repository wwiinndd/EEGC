#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stew_rf.py — STEW（2 类 mental workload）的 R / F 两臂。

数据：`/home/argonaut/DataDisk/Mental load/Workload_STEW/`
  - 48 被试 × {hi, lo} 各一个文件；每个文件 150 s × 14 导 @128 Hz；
  - 通道顺序：AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4；
  - hi = 高 workload（1），lo = 低/rest（0）。

协议（先定死）：
  - train = sub01–sub36，test = sub37–sub48；
  - 每个文件取 15 个 10 s 窗；Welch 5 频带 log power → 14×5=70 维/窗；
  - R：4 条 workload 先验规则，阈值只从 train 取；
  - F：train 内被试分组 5 折选 plan；test 只跑一次；
  - 报告 BA/AUC/逐类 recall；chance .5。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path("/home/argonaut/DataDisk/Mental load/Workload_STEW")
FS = 128.0
SEG_S = 10.0
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
CH = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1", "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]
FRONTAL = [0, 2, 11, 13]  # AF3 F3 F4 AF4
PAIRS = [(0, 13), (1, 12), (2, 11), (3, 10), (4, 9), (5, 8), (6, 7)]


def files() -> list[dict]:
    out = []
    for p in sorted(BASE.glob("sub*_*.txt")):
        m = re.match(r"sub(\d+)_(hi|lo)\.txt", p.name)
        if not m:
            continue
        out.append({"path": p, "subject": int(m.group(1)), "y": 1 if m.group(2) == "hi" else 0})
    return out


def feats(path: Path) -> np.ndarray:
    x = np.loadtxt(path)
    seg = int(SEG_S * FS)
    n = len(x) // seg
    x = x[: n * seg].reshape(n, seg, len(CH)).transpose(0, 2, 1)
    f, psd = welch(x, fs=FS, nperseg=min(256, seg), noverlap=min(128, seg // 2), axis=-1)
    parts = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        parts.append(np.log10(psd[..., m].mean(axis=-1) + 1e-12))
    return np.stack(parts, axis=1)  # (n,5,14)


def bank(F: np.ndarray) -> dict[str, np.ndarray]:
    rel = F - F.mean(axis=1, keepdims=True)
    band_mean = F.mean(axis=2)
    left = [l for l, _ in PAIRS]
    right = [r for _, r in PAIRS]
    asym = np.abs(F[:, :, left] - F[:, :, right]).max(axis=2)
    theta = rel[:, 1, :].mean(axis=1)
    alpha = rel[:, 2, :].mean(axis=1)
    beta = rel[:, 3, :].mean(axis=1)
    theta_alpha = F[:, 1, :].mean(axis=1) - F[:, 2, :].mean(axis=1)
    engagement = F[:, 3, :].mean(axis=1) - 0.5 * (F[:, 2, :].mean(axis=1) + F[:, 1, :].mean(axis=1))
    rules = np.stack([theta, alpha, theta_alpha, engagement], axis=1)
    stats = np.concatenate([F.mean(axis=2), F.std(axis=2), F.min(axis=2), F.max(axis=2), rules], axis=1)
    ratios = np.concatenate([
        (F[:, 1, :] - F[:, 2, :]).mean(axis=1, keepdims=True),
        (F[:, 3, :] - F[:, 2, :]).mean(axis=1, keepdims=True),
        (F[:, 0, :] - F[:, 2, :]).mean(axis=1, keepdims=True),
        asym.mean(axis=1, keepdims=True),
    ], axis=1)
    return {
        "bp70": F.reshape(len(F), -1),
        "rel70": rel.reshape(len(F), -1),
        "bp5": band_mean,
        "bp5_rules": np.concatenate([band_mean, rules], axis=1),
        "asym": np.concatenate([F.reshape(len(F), -1), asym], axis=1),
        "stats": stats,
        "ratios": ratios,
    }


def make_clf(name):
    if name == "lda":
        return make_pipeline(StandardScaler(), LDA(solver="lsqr", shrinkage="auto"))
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))


def file_ba(recs, y, prob):
    by = {}
    for r, t, p in zip(recs, y, prob):
        by.setdefault(r, []).append((int(t), float(p)))
    yt, pp = [], []
    for r, rows in by.items():
        yt.append(rows[0][0]); pp.append(float(np.mean([x[1] for x in rows])))
    yp = [int(p >= 0.5) for p in pp]
    return {"ba": float(balanced_accuracy_score(yt, yp)), "auc": float(roc_auc_score(yt, pp)),
            "recall_lo": float(recall_score(yt, yp, pos_label=0)),
            "recall_hi": float(recall_score(yt, yp, pos_label=1)), "n_files": len(yt)}


PLANS = [(f"bp70_{c}", "bp70", c) for c in ("logreg", "lda")] + [
    ("rel70_logreg", "rel70", "logreg"), ("bp5_logreg", "bp5", "logreg"),
    ("bp5_rules_logreg", "bp5_rules", "logreg"), ("asym_logreg", "asym", "logreg"),
    ("stats_logreg", "stats", "logreg"), ("stats_lda", "stats", "lda"),
    ("ratios_logreg", "ratios", "logreg"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="STEW R/F")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    items = files()
    data = []
    for it in items:
        data.append({"subject": it["subject"], "y": it["y"], "path": it["path"], "F": feats(it["path"])})
    train = [d for d in data if d["subject"] <= 36]
    test = [d for d in data if d["subject"] >= 37]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    def stack(ds):
        X = np.concatenate([d["F"] for d in ds])
        subj = np.concatenate([[d["subject"]] * len(d["F"]) for d in ds])
        y = np.concatenate([[d["y"]] * len(d["F"]) for d in ds])
        rec = np.concatenate([[str(d["path"])] * len(d["F"]) for d in ds])
        return X, y, subj, rec

    Xtr, ytr, subj_tr, rec_tr = stack(train)
    Xte, yte, subj_te, rec_te = stack(test)
    btr, bte = bank(Xtr), bank(Xte)
    groups = np.array(subj_tr)
    gkf = GroupKFold(n_splits=5)

    rows = []
    for pid, key, clf_name in PLANS:
        scores = []
        for tr, va in gkf.split(btr[key], ytr, groups):
            clf = make_clf(clf_name); clf.fit(btr[key][tr], ytr[tr])
            prob = clf.predict_proba(btr[key][va])[:, 1]
            scores.append(file_ba(rec_tr[va], ytr[va], prob)["ba"])
        rows.append({"plan": pid, "features": key, "clf": clf_name, "cv_ba": float(np.mean(scores))})
    best = max(rows, key=lambda r: r["cv_ba"])
    clf = make_clf(best["clf"]); clf.fit(btr[best["features"]], ytr)
    prob = clf.predict_proba(bte[best["features"]])[:, 1]
    f_eval = file_ba(rec_te, yte, prob)

    Rtr = btr["stats"][:, -4:]
    Rte = bte["stats"][:, -4:]
    q = lambda a, x: float(np.quantile(a, x))
    thr = {"theta_q75": q(Rtr[:, 0], .75), "alpha_q25": q(Rtr[:, 1], .25),
           "ta_q75": q(Rtr[:, 2], .75), "eng_q75": q(Rtr[:, 3], .75)}

    def votes(R):
        return ((R[:, 0] > thr["theta_q75"]).astype(int) + (R[:, 1] < thr["alpha_q25"]).astype(int)
                + (R[:, 2] > thr["ta_q75"]).astype(int) + (R[:, 3] > thr["eng_q75"]).astype(int)) / 4.0

    def file_scores(R, recs):
        acc = {}
        for r, v in zip(recs, votes(R)):
            acc.setdefault(r, []).append(v)
        return {r: float(np.mean(v)) for r, v in acc.items()}

    str_tr = file_scores(Rtr, rec_tr); str_te = file_scores(Rte, rec_te)
    best_r = None
    for t in (0.0, .25, .5, .75, 1.0):
        bas = []
        for s in sorted(set(subj_tr.tolist())):
            recs = [r for r in str_tr if any(d["subject"] == s and str(d["path"]) == r for d in train)]
            if not recs:
                continue
            yt = [next(d["y"] for d in train if str(d["path"]) == r) for r in recs]
            yp = [int(str_tr[r] >= t) for r in recs]
            if len(set(yt)) < 2:
                continue
            bas.append(balanced_accuracy_score(yt, yp))
        m = float(np.mean(bas)) if bas else 0
        if best_r is None or m > best_r[1]:
            best_r = (t, m)
    thr_vote, cv_r = best_r
    yt_te = [next(d["y"] for d in test if str(d["path"]) == r) for r in str_te]
    yp_te = [int(str_te[r] >= thr_vote) for r in str_te]
    r_eval = {"ba": float(balanced_accuracy_score(yt_te, yp_te)),
              "auc": float(roc_auc_score(yt_te, [str_te[r] for r in str_te])),
              "recall_lo": float(recall_score(yt_te, yp_te, pos_label=0)),
              "recall_hi": float(recall_score(yt_te, yp_te, pos_label=1)), "n_files": len(yt_te)}
    payload = {
        "schema": "stew_rf/v1",
        "split": {"train_subjects": [1, 36], "test_subjects": [37, 48],
                  "n_train_files": len(train), "n_test_files": len(test)},
        "R": {"thresholds": thr, "vote_threshold": thr_vote, "cv_ba": cv_r, "eval": r_eval},
        "F": {"plans": rows, "selected": best, "eval": f_eval},
        "chance": 0.5,
        "note": "STEW 未被既有实验使用；train/test 按被试预切分；R 阈值/F plan 只用 train",
    }
    (out / "stew_rf.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("R eval", r_eval, "cv", round(cv_r, 4), "thr", thr_vote)
    print("F selected", best, "eval", f_eval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
