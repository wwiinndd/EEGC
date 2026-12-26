#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""deap_trial_feats_fixed.py — DEAP trial 级诊断（修正标签，仅 G-dev s01–s24）。

背景（2026-11-12 审计）：`data_preprocessed_python/*.dat` 的 valence/arousal 标签
与 `data_preprocessed_matlab/*.mat` / `metadata_csv/participant_ratings.csv` 不一致——
一部分 >5 的评分被写成 `9−x`；EEG 数据与 dominance/liking 完全一致。
详见 `notes/deap-python-label-corruption-2026-11-12.md`。
本工具因此**只用 .mat 标签**（与官方评分一致），EEG 仍从 .dat 读（两者数据逐元素相同）。

与 `deap_trial_feats.py` 的区别（不改旧工具，保证 EXP-059 可逐字节复现）：
  - 标签来源：.mat（旧工具：.dat）；
  - gt5：=5 排除（旧工具：=5 记 0）；
  - 中位数：逐被试中位数且 `==median` 排除（旧工具：24 被试合并的全局中位数，tie 保留）；
  - 只跑 G-dev（s01–s24），不碰 s25–s32。

用法：
  .venv-analysis/bin/python tools/deap_trial_feats_fixed.py --dim arousal \
      --out runs/exp060-gdev-corrected-<ts>
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from primitives import bandpass_epochs  # noqa: E402

SFREQ = 128
START = 384
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
BAND_INDEX = {"delta": 0, "theta": 1, "alpha": 2, "beta": 3, "gamma": 4}
CH = {"F3": 2, "F4": 19, "F7": 3, "F8": 20}


def labels_for(ratings: np.ndarray, policy: str) -> tuple[np.ndarray, np.ndarray]:
    if policy == "gt5":
        lab = (ratings > 5.0).astype(int)
        keep = ratings != 5.0
        return lab, keep
    if policy == "subject_median":
        med = float(np.median(ratings))
        lab = (ratings > med).astype(int)
        keep = ratings != med
        return lab, keep
    raise ValueError(policy)


def features_for(X: np.ndarray) -> np.ndarray:
    per_ch = []
    for band in BANDS:
        per_ch.append(np.log(np.var(bandpass_epochs(X, SFREQ, band), axis=-1) + 1e-12))
    per_ch = np.stack(per_ch, axis=1)  # (40, 5, 32)
    band_mean = per_ch.mean(axis=2)
    dasm = per_ch[:, BAND_INDEX["alpha"], CH["F4"]] - per_ch[:, BAND_INDEX["alpha"], CH["F3"]]
    rasm = per_ch[:, BAND_INDEX["beta"], CH["F8"]] - per_ch[:, BAND_INDEX["beta"], CH["F7"]]
    return np.concatenate([band_mean, dasm[:, None], rasm[:, None]], axis=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="DEAP trial 级诊断（修正 .mat 标签，仅 G-dev）")
    ap.add_argument("--data-dir", default="/home/argonaut/DataDisk/Emotion/DEAP/data_preprocessed_python")
    ap.add_argument("--mat-dir", default="/home/argonaut/DataDisk/Emotion/DEAP/data_preprocessed_matlab")
    ap.add_argument("--dim", choices=("valence", "arousal"), required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    col = 0 if args.dim == "valence" else 1
    subjects = [f"s{i:02d}" for i in range(1, 25)]  # G-dev only

    Fs, ys = [], []
    for s in subjects:
        with open(Path(args.data_dir) / f"{s}.dat", "rb") as fh:
            d = pickle.load(fh, encoding="latin1")
        X = np.asarray(d["data"], dtype=np.float64)[:, :32, START:START + 60 * SFREQ]
        mat = loadmat(Path(args.mat_dir) / f"{s}.mat", variable_names=["labels"])
        r = np.asarray(mat["labels"], dtype=float)[:, col]
        Fs.append(features_for(X))
        ys.append(r)
    F = np.concatenate(Fs)
    subj = np.concatenate([[s] * 40 for s in subjects])

    results = {"dim": args.dim, "label_source": "mat", "subjects": subjects, "n_trials": int(len(F))}
    for policy in ("gt5", "subject_median"):
        labs, keeps = [], []
        for r in ys:
            lab, keep = labels_for(r, policy)
            labs.append(lab)
            keeps.append(keep)
        lab = np.concatenate(labs)
        keep = np.concatenate(keeps)
        P, y, sm = F[keep], lab[keep], subj[keep]
        results[policy] = {
            "n": int(len(y)),
            "n0": int((y == 0).sum()),
            "n1": int((y == 1).sum()),
            "n_excluded": int((~keep).sum()),
            "n_subjects": len(set(sm.tolist())),
        }
        for clf_name in ("lda", "logreg_bal"):
            e0 = []
            for s in subjects:
                ix = np.where(sm == s)[0]
                if len(set(y[ix].tolist())) < 2:
                    continue
                k = min(5, min(Counter(y[ix].tolist()).values()))
                if k < 2:
                    continue
                skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=20261111)
                scores = []
                for tr, te in skf.split(P[ix], y[ix]):
                    clf = (
                        LogisticRegression(max_iter=2000, class_weight="balanced")
                        if clf_name == "logreg_bal"
                        else LDA(solver="lsqr", shrinkage="auto")
                    )
                    clf.fit(P[ix][tr], y[ix][tr])
                    scores.append(balanced_accuracy_score(y[ix][te], clf.predict(P[ix][te])))
                e0.append(float(np.mean(scores)))
            pred = np.empty(len(y), dtype=int)
            for s in subjects:
                tr, te = sm != s, sm == s
                clf = (
                    LogisticRegression(max_iter=2000, class_weight="balanced")
                    if clf_name == "logreg_bal"
                    else LDA(solver="lsqr", shrinkage="auto")
                )
                clf.fit(P[tr], y[tr])
                pred[te] = clf.predict(P[te])
            results[policy][clf_name] = {
                "E0": float(np.mean(e0)),
                "E2": float(balanced_accuracy_score(y, pred)),
            }
            print(policy, clf_name, results[policy][clf_name])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"deap_trial_feats_fixed_{args.dim}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
