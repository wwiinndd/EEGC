#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""deap_diag.py — DEAP 低性能诊断：评分分布、标签策略、窗口长度、相对功率。
> ⚠️ 2026-11-12：`.dat` 的 valence/arousal 标签部分为 `9−x`，本工具用 `.dat` labels 的结果不可用于新实验；
> 见 `notes/deap-python-label-corruption-2026-11-12.md`。新代码请用 `.mat`/CSV labels（参考 `tools/deap_trial_feats_fixed.py`）。


只跑 G-dev（s01–s24），输出各变体的 E0（被试内 5 折，按 trial 分组）与 E2（LOSO）BA。
"""
from __future__ import annotations
import argparse, json, pickle, sys
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from primitives import bandpass_epochs

SFREQ = 128
START = 384
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]

def feats_for(X, win, rel):
    """X: (trials, ch, samples); win in seconds; return (n, d) per window."""
    n = X.shape[2] // (win * SFREQ)
    seg = X[:, :, : n * win * SFREQ].reshape(X.shape[0], X.shape[1], n, win * SFREQ)
    seg = seg.transpose(0, 2, 1, 3)  # trial, win, ch, t
    F = np.stack([np.log(np.var(bandpass_epochs(seg.reshape(-1, X.shape[1], win * SFREQ), SFREQ, b), axis=-1) + 1e-12)
                  for b in BANDS], axis=1)  # (N, bands, ch)
    if rel:
        F = F - F.mean(axis=1, keepdims=True)
    return F.reshape(len(F), -1), n

def policies(labels_raw, policy):
    y = labels_raw - 5.0
    if policy == "gt5": return (y > 0).astype(int), np.ones(len(y), bool)
    if policy == "excl05": m = np.abs(y) >= 0.5; return (y > 0).astype(int), m
    if policy == "excl10": m = np.abs(y) >= 1.0; return (y > 0).astype(int), m
    if policy == "median": return (y > np.median(y)).astype(int), np.ones(len(y), bool)
    raise ValueError(policy)

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/argonaut/DataDisk/Emotion/DEAP/data_preprocessed_python")
    ap.add_argument("--dim", choices=("valence", "arousal"), default="valence")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    col = 0 if args.dim == "valence" else 1
    subs = [f"s{i:02d}" for i in range(1, 25)]
    Xs, ys, subj, trial = [], [], [], []
    raw_ratings = []
    for s in subs:
        with open(Path(args.data_dir) / f"{s}.dat", "rb") as fh:
            d = pickle.load(fh, encoding="latin1")
        X = np.asarray(d["data"], dtype=np.float64)[:, :32, START:START + 60 * SFREQ]
        r = np.asarray(d["labels"], dtype=float)[:, col]
        raw_ratings.extend(r.tolist())
        Xs.append(X); ys.append(r)
    raw = np.concatenate([y for y in ys])
    stats = {"n_trials": int(len(raw)), "gt5_pos": int((raw > 5).sum()), "lt5_neg": int((raw < 5).sum()),
             "eq5": int((raw == 5).sum()), "abs_lt_05": int((np.abs(raw - 5) < 0.5).sum()),
             "abs_lt_10": int((np.abs(raw - 5) < 1.0).sum())}
    variants = [
        ("gt5_1s_abs", "gt5", 1, False),
        ("excl05_1s_abs", "excl05", 1, False),
        ("excl10_1s_abs", "excl10", 1, False),
        ("median_1s_abs", "median", 1, False),
        ("gt5_2s_abs", "gt5", 2, False),
        ("gt5_1s_rel", "gt5", 1, True),
    ]
    results = {}
    for name, pol, win, rel in variants:
        F, nwin = feats_for(np.concatenate(Xs), win, rel)
        N = len(F)
        keep = np.zeros(N, bool); lab = np.zeros(N, int); subj_w = np.empty(N, object); trial_w = np.empty(N, int)
        pos = 0
        for si, s in enumerate(subs):
            y, m = policies(ys[si], pol)
            for t in range(len(y)):
                sl = slice(pos, pos + nwin); pos += nwin
                keep[sl] = bool(m[t]); lab[sl] = int(y[t]); subj_w[sl] = s; trial_w[sl] = t
        F = F[keep]; lab = lab[keep]; subj_w = subj_w[keep]; trial_w = trial_w[keep]
        # E0: 按 trial 分组 5 折（避免同 trial 窗口泄漏）
        e0 = []
        for s in subs:
            ix = np.where(subj_w == s)[0]
            if len(ix) == 0: continue
            trials = np.unique(trial_w[ix])
            tlab = np.array([lab[ix][trial_w[ix] == t][0] for t in trials])
            if len(set(tlab)) < 2: continue
            k = min(5, min(Counter(tlab).values()))
            if k < 2:
                continue
            skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=20261111)
            scores = []
            for tr, te in skf.split(trials, tlab):
                trm = np.isin(trial_w[ix], trials[tr]); tem = np.isin(trial_w[ix], trials[te])
                clf = LDA(solver="lsqr", shrinkage="auto")
                clf.fit(F[ix][trm], lab[ix][trm])
                scores.append(balanced_accuracy_score(lab[ix][tem], clf.predict(F[ix][tem])))
            e0.append(float(np.mean(scores)))
        yp = np.empty(len(lab), dtype=int)
        for s in subs:
            tr = subj_w != s; te = subj_w == s
            clf = LDA(solver="lsqr", shrinkage="auto"); clf.fit(F[tr], lab[tr]); yp[te] = clf.predict(F[te])
        e2 = float(balanced_accuracy_score(lab, yp))
        results[name] = {"E0": float(np.mean(e0)) if e0 else None, "E2": e2, "n_windows": int(len(lab)),
                         "n_trials": int(len(np.unique(list(zip(subj_w, trial_w)))))}
        print(name, results[name])
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "deap_diag.json").write_text(json.dumps({"dim": args.dim, "ratings": stats, "variants": results},
                                                   ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("rating stats", stats)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
