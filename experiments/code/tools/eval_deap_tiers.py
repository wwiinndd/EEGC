#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_deap_tiers.py — DEAP 情绪 2 类的 E0/E2 基线（LDA，clip=trial 分组）。"""
> ⚠️ 2026-11-12：`.dat` 的 valence/arousal 标签部分为 `9−x`，本工具用 `.dat` labels 的结果不可用于新实验；
> 见 `notes/deap-python-label-corruption-2026-11-12.md`。新代码请用 `.mat`/CSV labels（参考 `tools/deap_trial_feats_fixed.py`）。

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from subset_any import load_subset_any  # noqa: E402
from primitives import bandpass_epochs  # noqa: E402
from dataset_meta import resolve_sfreq  # noqa: E402

BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]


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
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    m, X, y, subj, sess, tid, _ = load_subset_any(Path(args.manifest))
    X = np.asarray(X, dtype=np.float64); subj = np.asarray(subj)
    sfreq, _ = resolve_sfreq(Path(args.manifest), None)
    trials = []
    with open(Path(m["source"]["meta"]["path"]), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            trials.append(int(row["trial"]))
    trials = np.asarray(trials)
    F = np.concatenate([np.log(np.var(bandpass_epochs(X, sfreq, b), axis=-1) + 1e-12) for b in BANDS], axis=1)
    keys = list(zip(subj.tolist(), trials.tolist()))
    groups = defaultdict(list)
    for i, k in enumerate(keys): groups[k].append(i)
    order = sorted(groups); clip_idx = [np.asarray(groups[k]) for k in order]
    s_c = np.asarray([k[0] for k in order])
    y_c = np.asarray([Counter(y[ix]).most_common(1)[0][0] for ix in clip_idx])
    F_c = np.stack([F[ix].mean(axis=0) for ix in clip_idx])
    subj_clips = {s: np.array([i for i, k in enumerate(order) if k[0] == s]) for s in sorted(set(s_c))}

    def vote_ba(clf, clips):
        if len(clf.classes_) < 2:
            return float("nan")
        preds = []
        for c in clips:
            p = clf.predict(F[clip_idx[c]])
            preds.append(Counter(p).most_common(1)[0][0])
        return ba_itt([y_c[c] for c in clips], preds)

    # E0 within-subject 5-fold over clips
    e0 = {}
    for s, clips in subj_clips.items():
        cnt = Counter([y_c[c] for c in clips])
        k = min(5, min(cnt.values()))
        if k < 2:
            continue
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=20261111)
        vf, vv = [], []
        for tr, te in skf.split(clips, [y_c[c] for c in clips]):
            trc, tec = clips[tr], clips[te]
            tr_seg = np.concatenate([clip_idx[c] for c in trc])
            if len(set(y[tr_seg].tolist())) < 2:
                continue
            clf = LDA(solver="lsqr", shrinkage="auto"); clf.fit(F[tr_seg], y[tr_seg])
            vv.append(vote_ba(clf, tec))
            if len(set(y_c[trc].tolist())) < 2:
                continue
            clf_f = LDA(solver="lsqr", shrinkage="auto"); clf_f.fit(F_c[trc], y_c[trc])
            vf.append(balanced_accuracy_score(y_c[tec], clf_f.predict(F_c[tec])))
        if vv and vf:
            e0[s] = {"vote": float(np.mean(vv)), "feature_mean": float(np.mean(vf))}
    # E2 LOSO
    e2 = {}
    for s, clips in subj_clips.items():
        tr = np.concatenate([clip_idx[c] for c in range(len(order)) if s_c[c] != s])
        clf = LDA(solver="lsqr", shrinkage="auto"); clf.fit(F[tr], y[tr])
        clf_f = LDA(solver="lsqr", shrinkage="auto")
        tr_c = np.array([c for c in range(len(order)) if s_c[c] != s])
        clf_f.fit(F_c[tr_c], y_c[tr_c])
        e2[s] = {"vote": vote_ba(clf, clips),
                 "feature_mean": float(balanced_accuracy_score(y_c[clips], clf_f.predict(F_c[clips])))}

    def summ(d, key):
        vals = [v[key] for v in d.values()]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                "per_subject": {k: round(v[key], 4) for k, v in d.items()}}
    res = {"schema": "deap_tiers/v1", "manifest": args.manifest,
           "n_segments": int(len(y)), "n_clips": len(order), "n_subjects": len(subj_clips),
           "tier": {"E0_within_subject": {"vote": summ(e0, "vote"), "feature_mean": summ(e0, "feature_mean")},
                    "E2_cross_subject": {"vote": summ(e2, "vote"), "feature_mean": summ(e2, "feature_mean")}},
           "note": "E1 不适用（DEAP 无 session 结构）"}
    (out / "tiers.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# DEAP E0/E2 基线", "", f"manifest: `{args.manifest}`；segments={len(y)}；clips={len(order)}；subjects={len(subj_clips)}", "",
             "| 层 | vote | feature_mean |", "|---|---:|---:|",
             f"| E0 within-subject | {res['tier']['E0_within_subject']['vote']['mean']:.4f} | {res['tier']['E0_within_subject']['feature_mean']['mean']:.4f} |",
             f"| E2 cross-subject | {res['tier']['E2_cross_subject']['vote']['mean']:.4f} | {res['tier']['E2_cross_subject']['feature_mean']['mean']:.4f} |"]
    (out / "tiers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[3:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
