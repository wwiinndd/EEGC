#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""deap_combined_calib.py — E3+E4 组合：先无标签逐被试归一化，再用 N 个有标签 clip 重训。

流程（每折）：
  1) 每个被试用自己的**全部无标签段**估计 μ/σ，逐维 z-score（E3/F-adapt 部分）；
  2) 源域 = 其余被试的归一化段；目标被试随机 N 个 clip 的标签用于 retrain；
  3) 在目标剩余 clip 上评估；聚合 vote（主）/ feature_mean（次）。
标签预算：used_target=N（clip），selection 不用标签。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from subset_any import load_subset_any  # noqa: E402
from primitives import bandpass_epochs  # noqa: E402
from dataset_meta import resolve_sfreq  # noqa: E402
import csv

BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
SFREQ = None  # 从 manifest 读（DEAP=128）


def ba_itt(y_true, y_pred):
    vals = []
    for c in sorted(set(y_true)):
        m = np.asarray(y_true) == c
        vals.append(float(np.mean([p == c for p, mm in zip(y_pred, m) if mm])))
    return float(np.mean(vals))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="20261110,20261111,20261112")
    ap.add_argument("--n-grid", default="2,5,10,20")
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
    sfreq, _ = resolve_sfreq(Path(args.manifest), None)
    F = np.concatenate([np.log(np.var(bandpass_epochs(X, sfreq, b), axis=-1) + 1e-12) for b in BANDS], axis=1)

    keys = list(zip(subjects.tolist(), sessions.tolist(), trials.tolist()))
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    order = sorted(groups); clip_idx = [np.asarray(groups[k]) for k in order]
    s_c = np.asarray([k[0] for k in order])
    y_c = np.asarray([Counter(y[ix]).most_common(1)[0][0] for ix in clip_idx])
    subj_clips = {s: np.array([i for i, k in enumerate(order) if k[0] == s]) for s in sorted(set(s_c))}
    subj_seg = {s: np.where(subjects == s)[0] for s in sorted(set(subjects))}

    # E3 归一化（全部无标签段）
    Fn = np.empty_like(F)
    for s, idx in subj_seg.items():
        mu = F[idx].mean(axis=0); sd = F[idx].std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        Fn[idx] = (F[idx] - mu) / sd
    print(f"segments={len(y)} clips={len(order)} subjects={len(subj_seg)} (normalized; sfreq={sfreq})")

    def run(n, seed):
        per_vote, per_fm = {}, {}
        for s in sorted(subj_clips):
            rng = np.random.default_rng(int(hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()[:16], 16))
            cal = rng.choice(subj_clips[s], size=min(n, max(0, len(subj_clips[s]) - 5)), replace=False)
            ev = np.array([c for c in subj_clips[s] if c not in set(cal.tolist())])
            tr_clips = np.array([c for c in range(len(order)) if s_c[c] != s])
            tr_seg = np.concatenate([clip_idx[c] for c in tr_clips])
            cal_seg = np.concatenate([clip_idx[c] for c in cal]) if len(cal) else np.array([], dtype=int)
            X_tr = np.concatenate([Fn[tr_seg], Fn[cal_seg]]) if len(cal_seg) else Fn[tr_seg]
            yy_tr = np.concatenate([y[tr_seg], y[cal_seg]]) if len(cal_seg) else y[tr_seg]
            clf = LDA(solver="lsqr", shrinkage="auto"); clf.fit(X_tr, yy_tr)
            preds = []
            for c in ev:
                p = clf.predict(Fn[clip_idx[c]])
                cnt = Counter(p); top = cnt.most_common()
                preds.append(None if (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0])
            per_vote[s] = ba_itt([y_c[c] for c in ev], preds)
            # feature_mean：归一化后 clip 均值
            Fn_c = np.stack([Fn[ix].mean(axis=0) for ix in clip_idx])
            clf_fm = LDA(solver="lsqr", shrinkage="auto")
            clf_fm.fit(np.concatenate([Fn_c[tr_clips], Fn_c[cal]]), np.concatenate([y_c[tr_clips], y_c[cal]]))
            per_fm[s] = float(balanced_accuracy_score(y_c[ev], clf_fm.predict(Fn_c[ev])))
        return {"n": n, "seed": seed,
                "vote": {"mean": float(np.mean(list(per_vote.values()))),
                         "per_subject": {k: round(float(v), 4) for k, v in per_vote.items()}},
                "feature_mean": {"mean": float(np.mean(list(per_fm.values()))),
                                 "per_subject": {k: round(float(v), 4) for k, v in per_fm.items()}}}

    seeds = [int(x) for x in args.seeds.split(",")]
    grid = [int(x) for x in args.n_grid.split(",")]
    res = {"schema": "deap_combined_calib/v1", "manifest": args.manifest,
           "protocol": "E3 normalization (all unlabeled segments) + E4 retrain (N labeled clips)",
           "curve": [run(n, sd) for n in grid for sd in seeds]}
    (out / "deap_combined.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")

    def agg(n, key):
        vals = [r[key]["mean"] for r in res["curve"] if r["n"] == n]
        return float(np.mean(vals)), [round(v, 3) for v in vals]

    lines = ["# DEAP · E3+E4 组合（归一化 + N 个有标签 clip）", "",
             f"manifest: `{args.manifest}`；clips={len(order)}；seeds={seeds}", "",
             "| N（有标签 clip） | vote | feature_mean |", "|---:|---:|---:|"]
    for n in grid:
        v, vs = agg(n, "vote"); f, _ = agg(n, "feature_mean")
        lines.append(f"| {n} | {v:.4f}（{vs}） | {f:.4f} |")
    (out / "deap_combined.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = {"schema": "process/v1", "arm": "E4", "variant": "combined_E3+E4", "run_dir": str(out),
            "deterministic": False, "tool": "tools/deap_combined_calib.py",
            "inputs": {"manifest": args.manifest, "seeds": seeds, "n_grid_clips": grid},
            "protocol": {"tier": "E4_online_labeled", "variant": "normalize_then_retrain",
                         "unit": "clip", "aggregation_primary": "vote",
                         "aggregation_secondary": "feature_mean"},
            "labels": {"used_source": True, "used_target": max(grid), "used_target_unit": "clip",
                       "selection_used_target": False, "test_used_for_selection": False,
                       "transductive_features": True,
                       "note": "E3 归一化用目标无标签特征；E4 retrain 用 N 个目标标签"},
            "records": {"combined_json": "deap_combined.json", "combined_md": "deap_combined.md"}}
    (out / "process.json").write_text(json.dumps(proc, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")
    print("\n".join(lines[3:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
