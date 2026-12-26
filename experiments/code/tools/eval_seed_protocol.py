#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""eval_seed_protocol.py — SEED 上「段级 vs trial(clip)级」协议对照（LDA 310-D）。

目的（26-task-design 的应用）：在同一批数据上分离两个因素：
  1) 数据规模（每类 60 → 250 段/被试）；
  2) 聚合粒度（1 s 段级 vs 按 clip 聚合后判定）。
聚合两种做法都报：
  - feature_mean：把同一 clip 的 310 维特征取平均，再 LDA；
  - vote：段级 LDA 的预测按 clip 多数投票。
指标：被试级 LOSO（跨被试零校准）的 BA(ITT)，以及逐被试 BA。

用法：
  .venv-analysis/bin/python tools/eval_seed_protocol.py \
    --manifest data/subsets/dev-seed-750-s11.json --out runs/<rid>/protocol-750
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipelines"))
from subset_any import load_subset_any  # noqa: E402
from primitives import bandpass_epochs  # noqa: E402

BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
SFREQ = 200.0


def ba(y_true, y_pred):
    vals = []
    for c in sorted(set(y_true)):
        m = np.asarray(y_true) == c
        vals.append(float(np.mean(np.asarray(y_pred)[m] == c)))
    return float(np.mean(vals))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="negative,neutral,positive")
    args = ap.parse_args(argv)
    off = Path(args.out)
    off.mkdir(parents=True, exist_ok=True)

    m, X, y, subjects, sessions, trial_ids, idx = load_subset_any(Path(args.manifest))
    X = np.asarray(X, dtype=np.float64)
    subjects = np.asarray(subjects)
    # clip 键：meta.csv 的 (session, trial)
    meta_path = Path(m["source"]["meta"]["path"])
    clip_key = []
    with open(meta_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            clip_key.append(f"{row['session']}|t{int(row['trial']):02d}")
    clip_key = np.asarray(clip_key)
    print(f"n_segments={len(y)} n_subjects={len(set(subjects))} n_clips={len(set(zip(subjects, clip_key)))}")

    # 310-D 特征：5 band log variance
    feats = [np.log(np.var(bandpass_epochs(X, SFREQ, b), axis=-1) + 1e-12) for b in BANDS]
    F = np.concatenate(feats, axis=1)

    def loso(Fm, ym, subjm, tag):
        yp = np.empty(len(ym), dtype=object)
        for s in sorted(set(subjm)):
            tr = subjm != s
            te = subjm == s
            clf = LDA(solver="lsqr", shrinkage="auto")
            clf.fit(Fm[tr], ym[tr])
            yp[te] = clf.predict(Fm[te])
        per = {s: float(ba(ym[subjm == s], yp[subjm == s])) for s in sorted(set(subjm))}
        return {"tag": tag, "n": int(len(ym)), "balanced_accuracy": ba(ym, yp),
                "per_subject": {k: round(v, 4) for k, v in per.items()}, "pred": yp}

    seg = loso(F, y, subjects, "segment_level")

    # 被试内 5 折（段级），用于协议对照
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import balanced_accuracy_score
    ws = []
    for s in sorted(set(subjects)):
        ix = np.where(subjects == s)[0]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261111)
        yp = np.empty(len(ix), dtype=object)
        for tr, te in skf.split(F[ix], y[ix]):
            clf = LDA(solver="lsqr", shrinkage="auto")
            clf.fit(F[ix][tr], y[ix][tr])
            yp[te] = clf.predict(F[ix][te])
        ws.append(float(balanced_accuracy_score(y[ix], yp)))
    within = {"n_subjects": len(ws), "mean": float(np.mean(ws)), "min": float(np.min(ws)),
              "max": float(np.max(ws)), "per_subject": [round(v, 4) for v in ws]}

    # clip 级：特征平均
    keys = list(zip(subjects.tolist(), clip_key.tolist()))
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    F_clip = np.stack([F[ix].mean(axis=0) for ix in groups.values()])
    y_clip = np.asarray([Counter(y[ix]).most_common(1)[0][0] for ix in groups.values()])
    s_clip = np.asarray([k[0] for k in groups])
    clip_feat = loso(F_clip, y_clip, s_clip, "clip_feature_mean")

    # 被试内 5 折（clip 级）
    wc = []
    for s in sorted(set(s_clip)):
        ix = np.where(s_clip == s)[0]
        if len(set(y_clip[ix])) < 3 or len(ix) < 5:
            continue
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261111)
        yp = np.empty(len(ix), dtype=object)
        for tr, te in skf.split(F_clip[ix], y_clip[ix]):
            clf = LDA(solver="lsqr", shrinkage="auto")
            clf.fit(F_clip[ix][tr], y_clip[ix][tr])
            yp[te] = clf.predict(F_clip[ix][te])
        wc.append(float(balanced_accuracy_score(y_clip[ix], yp)))
    within_clip = {"n_subjects": len(wc), "mean": float(np.mean(wc)) if wc else None,
                   "min": float(np.min(wc)) if wc else None, "max": float(np.max(wc)) if wc else None}

    # clip 级：段级预测多数投票
    pred_by_clip = {}
    for k, ix in groups.items():
        votes = Counter(seg["pred"][i] for i in ix)
        pred_by_clip[k] = votes.most_common(1)[0][0]
    vote_pred = np.asarray([pred_by_clip[k] for k in groups])
    per_vote = {s: ba(y_clip[s_clip == s], vote_pred[s_clip == s]) for s in sorted(set(s_clip))}
    clip_vote = {"tag": "clip_vote", "n": int(len(y_clip)),
                 "balanced_accuracy": ba(y_clip, vote_pred),
                 "per_subject": per_vote}

    res = {
        "schema": "seed_protocol_eval/v1",
        "manifest": args.manifest,
        "n_segments": int(len(y)),
        "n_clips": int(len(y_clip)),
        "n_subjects": int(len(set(subjects))),
        "features": "62ch x 5 band log-variance = 310",
        "classifier": "LDA(lsqr, shrinkage=auto)",
        "protocol": "subject-level LOSO (cross-subject, zero target calibration)",
        "segment_level": {k: v for k, v in seg.items() if k != "pred"},
        "clip_feature_mean": {k: v for k, v in clip_feat.items() if k != "pred"},
        "clip_vote": {k: (v if k != "per_subject" else {kk: float(vv) for kk, vv in v.items()})
                      for k, v in clip_vote.items()},
        "within_subject_segment": within,
        "within_subject_clip": within_clip,
    }
    (off / "protocol.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    with open(off / "predictions-segment.jsonl", "w", encoding="utf-8") as fh:
        for i in range(len(y)):
            fh.write(json.dumps({"trial_id": str(trial_ids[i]), "subject_id": str(subjects[i]),
                                 "clip": clip_key[i], "y_true": str(y[i]),
                                 "y_pred": str(seg["pred"][i])}, ensure_ascii=False) + "\n")
    lines = ["# SEED 协议对照（段级 vs clip 级）", "",
             f"manifest: `{args.manifest}`；n_segments={len(y)}；n_clips={len(y_clip)}", "",
             "| 口径 | n | BA(跨被试 LOSO) |", "|---|---:|---:|"]
    for key, label in (("segment_level", "段级"), ("clip_feature_mean", "clip 特征平均"),
                       ("clip_vote", "clip 多数投票")):
        r = res[key]
        lines.append(f"| {label} | {r['n']} | {r['balanced_accuracy']:.4f} |")
    lines += ["", f"- 被试内 5 折（段级）：{within['mean']:.4f}（{within['min']:.3f}–{within['max']:.3f}）",
              f"- 被试内 5 折（clip 级）：{within_clip['mean'] if within_clip['mean'] is not None else 'n/a'}"]
    (off / "protocol.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[4:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
