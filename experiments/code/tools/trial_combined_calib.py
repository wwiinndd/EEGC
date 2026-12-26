#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""trial_combined_calib.py — E3+E4 组合在 trial 级数据集（T1/T2）上的复验。

流程（每个 LOSO 折）：
  - 每个被试用自己的**全部无标签 trial** 做逐维 z-score（E3 部分）；
  - 源域 = 其余被试；目标被试随机 N 个有标签 trial 与源域一起重训 LDA（E4 部分）；
  - 评估目标被试剩余 trial；指标 = trial 级 BA(ITT)；
  - 对照：V0（不归一化）/ E3norm（只归一化，N=0）。
特征：log-bandpower（每通道每频带 log variance），LDA(lsqr, shrinkage=auto)。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from subset_any import load_subset_any  # noqa: E402
from primitives import bandpass_epochs  # noqa: E402
from dataset_meta import resolve_sfreq  # noqa: E402

BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]


def feats(manifest):
    m, X, y, subj, sess, tid, _ = load_subset_any(Path(manifest))
    X = np.asarray(X, dtype=np.float64)
    sfreq, _ = resolve_sfreq(Path(manifest), None)
    F = np.concatenate([np.log(np.var(bandpass_epochs(X, sfreq, b), axis=-1) + 1e-12) for b in BANDS], axis=1)
    return F, np.asarray(y), np.asarray(subj), sfreq


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="20261110,20261111,20261112")
    ap.add_argument("--n-grid", default="5,10,20,40")
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    F, y, subj, sfreq = feats(args.manifest)
    subs = sorted(set(subj))
    print(f"n={len(y)} subjects={len(subs)} features={F.shape[1]} sfreq={sfreq}")

    def loso(Fm):
        yp = np.empty(len(y), dtype=object)
        for s in subs:
            tr = subj != s; te = subj == s
            clf = LDA(solver="lsqr", shrinkage="auto"); clf.fit(Fm[tr], y[tr]); yp[te] = clf.predict(Fm[te])
        per = {s: float(balanced_accuracy_score(y[subj == s], yp[subj == s])) for s in subs}
        return float(np.mean(list(per.values()))), per

    Fn = np.empty_like(F)
    for s in subs:
        ix = subj == s
        mu = F[ix].mean(axis=0); sd = F[ix].std(axis=0); sd = np.where(sd < 1e-12, 1.0, sd)
        Fn[ix] = (F[ix] - mu) / sd

    v0, v0p = loso(F)
    e3, e3p = loso(Fn)
    seeds = [int(x) for x in args.seeds.split(",")]
    grid = [int(x) for x in args.n_grid.split(",")]
    curve = []
    for n in grid:
        rows = []
        for seed in seeds:
            per = {}
            for s in subs:
                ix = np.where(subj == s)[0]
                rng = np.random.default_rng(int(hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()[:16], 16))
                cal = rng.choice(ix, size=min(n, max(0, len(ix) - 5)), replace=False)
                ev = np.array([i for i in ix if i not in set(cal.tolist())])
                tr = np.where(subj != s)[0]
                X_tr = np.concatenate([Fn[tr], Fn[cal]])
                y_tr = np.concatenate([y[tr], y[cal]])
                clf = LDA(solver="lsqr", shrinkage="auto"); clf.fit(X_tr, y_tr)
                per[s] = float(balanced_accuracy_score(y[ev], clf.predict(Fn[ev])))
            rows.append({"seed": seed, "mean": float(np.mean(list(per.values()))),
                         "per_subject": {k: round(v, 4) for k, v in per.items()}})
        curve.append({"n": n, "runs": rows,
                      "mean": float(np.mean([r["mean"] for r in rows]))})
    res = {"schema": "trial_combined_calib/v1", "manifest": args.manifest,
           "n_trials": int(len(y)), "n_subjects": len(subs), "sfreq": sfreq,
           "v0": {"mean": v0, "per_subject": {k: round(v, 4) for k, v in v0p.items()}},
           "e3_norm": {"mean": e3, "per_subject": {k: round(v, 4) for k, v in e3p.items()}},
           "curve": curve}
    (out / "combined.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
    lines = ["# T1/T2 组合协议复验（归一化 + N 条标签）", "",
             f"manifest: `{args.manifest}`；n={len(y)}；subjects={len(subs)}；sfreq={sfreq}", "",
             "| 条件 | BA(ITT) |", "|---|---:|",
             f"| V0（不归一化） | {v0:.4f} |", f"| E3 只归一化 | {e3:.4f} |"]
    for c in curve:
        lines.append(f"| E3+E4 N={c['n']} | {c['mean']:.4f} |")
    (out / "combined.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = {"schema": "process/v1", "arm": "E4", "variant": "combined_E3+E4_trial", "run_dir": str(out),
            "deterministic": False, "tool": "tools/trial_combined_calib.py",
            "inputs": {"manifest": args.manifest, "seeds": seeds, "n_grid_trials": grid},
            "protocol": {"tier": "E4_online_labeled", "variant": "normalize_then_retrain",
                         "unit": "trial", "aggregation_primary": "trial-level"},
            "labels": {"used_source": True, "used_target": max(grid), "used_target_unit": "trial",
                       "selection_used_target": False, "test_used_for_selection": False,
                       "transductive_features": True,
                       "note": "E3 归一化用目标无标签 trial；E4 retrain 用 N 个目标标签"},
            "records": {"combined_json": "combined.json", "combined_md": "combined.md"}}
    (out / "process.json").write_text(json.dumps(proc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n".join(lines[3:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
