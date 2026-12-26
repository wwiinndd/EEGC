#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seed_f_adapt.py — SEED 上的 E3（F-adapt：无标签逐被试归一化）与固定 N 曲线。

协议（08-eval §8.1.2 / §8.1.3，按 27-eval-standard 的 clip 口径）：
  - 特征：310-D log-bandpower（62 导 × 5 频带）；
  - V0（E2 对照）：不归一化，LOSO；
  - F-adapt full：每个被试用自己的**全部无标签段**估计 μ/σ，逐维 z-score；训练/测试被试各自做；
  - F-adapt fixedN：测试被试只用随机 N 条无标签段估计 μ/σ（seed 与标签无关，3 个 seed），
    训练被试仍用全部段；N=0 即 V0；
  - 分类器固定 LDA(lsqr, shrinkage=auto)；评估单位 = clip；
    vote = 段预测多数投票（并列弃权，ITT 记错，主口径）；feature_mean = 段特征平均后分类（次口径）。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
from subset_any import load_subset_any  # noqa: E402
from primitives import bandpass_epochs  # noqa: E402

BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
SFREQ = 200.0


def ba_itt(y_true, y_pred):
    vals = []
    for c in sorted(set(y_true)):
        m = np.asarray(y_true) == c
        vals.append(float(np.mean([p == c for p, mm in zip(y_pred, m) if mm])))
    return float(np.mean(vals))


def clip_groups(subjects, sessions, trials):
    keys = list(zip(subjects.tolist(), sessions.tolist(), trials.tolist()))
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    order = sorted(groups)
    return order, [np.asarray(groups[k]) for k in order], np.asarray([k[0] for k in order])


def norm_stats(F, idx):
    mu = F[idx].mean(axis=0)
    sd = F[idx].std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="20261110,20261111,20261112")
    ap.add_argument("--n-grid", default="0,10,20,40,80,160,320,640,1280")
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    m, X, y, subjects, sessions, trial_ids, _ = load_subset_any(Path(args.manifest))
    X = np.asarray(X, dtype=np.float64)
    subjects = np.asarray(subjects); sessions = np.asarray(sessions)
    trials = []
    with open(Path(m["source"]["meta"]["path"]), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            trials.append(int(row["trial"]))
    trials = np.asarray(trials)
    F = np.concatenate([np.log(np.var(bandpass_epochs(X, SFREQ, b), axis=-1) + 1e-12) for b in BANDS], axis=1)
    order, clip_idx, s_c = clip_groups(subjects, sessions, trials)
    y_c = np.asarray([Counter(y[ix]).most_common(1)[0][0] for ix in clip_idx])
    subj_clips = {s: [i for i, k in enumerate(order) if k[0] == s] for s in sorted(set(s_c))}
    subj_seg = {s: np.where(subjects == s)[0] for s in sorted(set(subjects))}
    print(f"segments={len(y)} clips={len(order)} subjects={len(subj_seg)}")

    def adapt(s, n, seed, full):
        idx = subj_seg[s]
        if full:
            use = idx
        elif n == 0:
            return None
        else:
            h = hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()
            rng = np.random.default_rng(int(h[:16], 16))
            use = rng.choice(idx, size=min(n, len(idx)), replace=False)
        return norm_stats(F, use)

    def run(n, seed, full):
        Fn = np.empty_like(F)
        for s in sorted(subj_seg):
            st = adapt(s, n, seed, full)
            if st is None:
                Fn[subj_seg[s]] = F[subj_seg[s]]
            else:
                mu, sd = st
                Fn[subj_seg[s]] = (F[subj_seg[s]] - mu) / sd
        # clip 级特征（供 feature_mean）
        F_c = np.stack([Fn[ix].mean(axis=0) for ix in clip_idx])
        per_feat, per_vote = {}, {}
        for s, clips in subj_clips.items():
            tr = [c for c in range(len(order)) if order[c][0] != s]
            # feature_mean
            clf = LDA(solver="lsqr", shrinkage="auto")
            clf.fit(F_c[tr], y_c[tr])
            pf = float(balanced_accuracy_score(y_c[clips], clf.predict(F_c[clips])))
            # vote
            tr_seg = np.concatenate([clip_idx[c] for c in tr])
            clf2 = LDA(solver="lsqr", shrinkage="auto")
            clf2.fit(Fn[tr_seg], y[tr_seg])
            preds = []
            for c in clips:
                p = clf2.predict(Fn[clip_idx[c]])
                cnt = Counter(p); top = cnt.most_common()
                preds.append(None if (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0])
            pv = ba_itt([y_c[c] for c in clips], preds)
            per_feat[s] = pf; per_vote[s] = pv
        return {
            "n": n, "seed": seed, "full": full,
            "feature_mean": {"mean": float(np.mean(list(per_feat.values()))),
                             "std": float(np.std(list(per_feat.values()))),
                             "per_subject": {k: round(v, 4) for k, v in per_feat.items()}},
            "vote": {"mean": float(np.mean(list(per_vote.values()))),
                     "std": float(np.std(list(per_vote.values()))),
                     "per_subject": {k: round(v, 4) for k, v in per_vote.items()}},
        }

    seeds = [int(x) for x in args.seeds.split(",")]
    grid = [int(x) for x in args.n_grid.split(",")]
    res = {"schema": "seed_f_adapt/v1", "manifest": args.manifest,
           "n_segments": int(len(y)), "n_clips": len(order),
           "protocol": "E3 transductive per-subject z-score (no labels)",
           "v0": run(0, seeds[0], full=False),
           "full": run(0, seeds[0], full=True),
           "curve": [run(n, sd, full=False) for n in grid if n > 0 for sd in seeds]}
    (out / "f_adapt.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")

    def agg(m, k): return m[k]["mean"]
    lines = ["# SEED E3 · F-adapt（无标签逐被试归一化）", "",
             f"manifest: `{args.manifest}`；segments={len(y)}；clips={len(order)}", "",
             "| 条件 | vote BA | feature_mean BA |", "|---|---:|---:|",
             f"| V0（E2，无归一化） | {agg(res['v0'],'vote'):.4f} | {agg(res['v0'],'feature_mean'):.4f} |",
             f"| F-adapt full（全部无标签段） | {agg(res['full'],'vote'):.4f} | {agg(res['full'],'feature_mean'):.4f} |"]
    by_n = defaultdict(list)
    for r in res["curve"]:
        by_n[r["n"]].append(r)
    for n in sorted(by_n):
        vs = [agg(r, "vote") for r in by_n[n]]
        fs = [agg(r, "feature_mean") for r in by_n[n]]
        lines.append(f"| fixedN={n} | {np.mean(vs):.4f}（{[round(v,3) for v in vs]}） | {np.mean(fs):.4f} |")
    (out / "f_adapt.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = {"schema": "process/v1", "arm": "F-adapt", "run_dir": str(out), "deterministic": True,
            "tool": "tools/seed_f_adapt.py",
            "inputs": {"manifest": args.manifest, "seeds": seeds, "n_grid": grid},
            "protocol": {"tier": "E3_cross_subject_unlabeled_adaptation",
                         "aggregation_primary": "vote", "aggregation_secondary": "feature_mean",
                         "evaluation_unit": "clip"},
            "labels": {"used_source": True, "used_target": 0, "used_target_unit": "none",
                       "selection_used_target": False, "test_used_for_selection": False,
                       "transductive_features": True,
                       "note": "E3：只用目标被试无标签特征；目标标签 0"},
            "records": {"f_adapt_json": "f_adapt.json", "f_adapt_md": "f_adapt.md"}}
    (out / "process.json").write_text(json.dumps(proc, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
    print("\n".join(lines[3:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
