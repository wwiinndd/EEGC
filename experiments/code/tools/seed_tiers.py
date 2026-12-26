#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seed_tiers.py — SEED 统一评测分层（E0/E1/E2）与泄漏对照。

分层（详见 docs/analagent/27-eval-standard.md）：
  E0 within-session：同一被试同一 session 内，按 **clip 分组** 5 折（训练/测试 clip 不重叠）；
  E1 cross-session：同一被试，留一 session（3 折）；
  E2 cross-subject：LOSO（跨被试、零目标数据）。
对照（**禁止作为主表**）：
  L* segment-random：按段随机 5 折（同 clip 的段会同时进训练/测试）——量化泄漏抬高幅度。

统一口径：
  - 单位：官方 trial（clip）；两种聚合都报：
      * feature_mean：同 clip 的段特征取平均，再分类；
      * vote：段级分类器预测后按 clip 多数投票（并列→弃权，ITT 记错）；
  - 指标：clip 级 balanced accuracy；报被试平均与逐被试 std；n clips；
  - 特征/模型固定为 310-D log-bandpower + LDA(lsqr, shrinkage=auto)。
"""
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


def make_clips(subjects, sessions, trials):
    keys = list(zip(subjects.tolist(), sessions.tolist(), trials.tolist()))
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    order = sorted(groups)
    idxs = [np.asarray(groups[k]) for k in order]
    s = np.asarray([k[0] for k in order]); sess = np.asarray([k[1] for k in order])
    return order, idxs, s, sess


def vote_predict(F, y, tr_seg, te_clips, clip_idx, labels):
    clf = LDA(solver="lsqr", shrinkage="auto")
    clf.fit(F[tr_seg], y[tr_seg])
    out = []
    for ci in te_clips:
        preds = clf.predict(F[clip_idx[ci]])
        cnt = Counter(preds)
        top = cnt.most_common()
        out.append(None if (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    m, X, y, subjects, sessions, trial_ids, idx = load_subset_any(Path(args.manifest))
    X = np.asarray(X, dtype=np.float64)
    subjects = np.asarray(subjects); sessions = np.asarray(sessions)
    trials = []
    with open(Path(m["source"]["meta"]["path"]), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            trials.append(int(row["trial"]))
    trials = np.asarray(trials)
    F = np.concatenate([np.log(np.var(bandpass_epochs(X, SFREQ, b), axis=-1) + 1e-12) for b in BANDS], axis=1)
    order, clip_idx, s_c, sess_c = make_clips(subjects, sessions, trials)
    y_c = np.asarray([Counter(y[ix]).most_common(1)[0][0] for ix in clip_idx])
    F_c = np.stack([F[ix].mean(axis=0) for ix in clip_idx])
    F_by_clip = {k: F[ix] for k, ix in zip(order, clip_idx)}
    n_clips = len(order)
    print(f"segments={len(y)} subjects={len(set(subjects))} clips={n_clips}")

    def run_tier(clips_train_fn, clips_test_fn, tag):
        """clips_train_fn/test_fn: 给定 clip 列表 → 返回 list[(idx, key)]。"""
        per_feat, per_vote = {}, {}
        for s in sorted(set(s_c)):
            s_clips = [i for i, k in enumerate(order) if k[0] == s]
            vals_f, vals_v = [], []
            for tr_clips, te_clips in clips_train_fn(s, s_clips):
                tr_seg = np.concatenate([clip_idx[c] for c in tr_clips])
                clf = LDA(solver="lsqr", shrinkage="auto")
                clf.fit(F_c[tr_clips], y_c[tr_clips])
                vals_f.append(balanced_accuracy_score(y_c[te_clips], clf.predict(F_c[te_clips])))
                vals_v.append(ba_itt([y_c[c] for c in te_clips],
                                     vote_predict(F, y, tr_seg, te_clips, clip_idx, None)))
            per_feat[s] = float(np.mean(vals_f)) if vals_f else None
            per_vote[s] = float(np.mean(vals_v)) if vals_v else None
        def summ(d, key):
            vals = [v for v in d.values() if v is not None]
            return {"tier": tag, "aggregation": key, "n_units": n_clips, "n_subjects": len(vals),
                    "mean_ba": float(np.mean(vals)), "std_ba": float(np.std(vals)),
                    "per_subject": {k: round(float(v), 4) for k, v in d.items()}}
        return summ(per_feat, "feature_mean"), summ(per_vote, "vote")

    # E0 within-session: per subject×session, 5-fold over clips
    def e0_folds(s, s_clips):
        for sess in sorted(set(sess_c[s_clips])):
            ix = [c for c in s_clips if sess_c[c] == sess]
            if len(ix) < 5:
                continue
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261111)
            for tr, te in skf.split(ix, [y_c[c] for c in ix]):
                yield [ix[t] for t in tr], [ix[t] for t in te]
    e0f, e0v = run_tier(e0_folds, None, "E0_within_session_clip_grouped")

    # E1 cross-session: leave-one-session-out per subject
    def e1_folds(s, s_clips):
        for sess in sorted(set(sess_c[s_clips])):
            te = [c for c in s_clips if sess_c[c] == sess]
            tr = [c for c in s_clips if sess_c[c] != sess]
            if len(tr) < 5 or len(te) < 3:
                continue
            yield tr, te
    e1f, e1v = run_tier(e1_folds, None, "E1_cross_session")

    # E2 cross-subject: LOSO
    def e2_folds(s, s_clips):
        te = list(s_clips)
        tr = [i for i, k in enumerate(order) if k[0] != s]
        yield tr, te
    e2f, e2v = run_tier(e2_folds, None, "E2_cross_subject_clip")

    # L* leakage: segment-random 5-fold (forbidden for main table)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261111)
    seg_scores = []
    for tr, te in skf.split(F, y):
        clf = LDA(solver="lsqr", shrinkage="auto"); clf.fit(F[tr], y[tr])
        seg_scores.append(balanced_accuracy_score(y[te], clf.predict(F[te])))
    leak = {"tier": "L_segment_random_5fold", "mean_ba": float(np.mean(seg_scores)),
            "std_ba": float(np.std(seg_scores)), "note": "同 clip 相邻段跨 split，禁止主表"}

    res = {"schema": "seed_tiers/v1", "manifest": args.manifest, "n_segments": int(len(y)),
           "n_clips": n_clips, "features": "62ch x 5 band log-variance (310)",
           "classifier": "LDA(lsqr, shrinkage=auto)",
           "tiers": [e0f, e0v, e1f, e1v, e2f, e2v], "leakage_control": leak}
    (out / "tiers.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                    encoding="utf-8")
    lines = ["# SEED 分层评测（统一口径）", "",
             f"manifest: `{args.manifest}`；segments={len(y)}；clips={n_clips}", "",
             "| tier | aggregation | n clips | 被试 | BA mean | BA std |", "|---|---|---:|---:|---:|---:|"]
    for r in res["tiers"]:
        lines.append(f"| {r['tier']} | {r['aggregation']} | {r['n_units']} | {r['n_subjects']} "
                     f"| {r['mean_ba']:.4f} | {r['std_ba']:.4f} |")
    lines += ["", f"泄漏对照（禁止主表）：{leak['tier']} BA={leak['mean_ba']:.4f}"]
    (out / "tiers.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[3:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
