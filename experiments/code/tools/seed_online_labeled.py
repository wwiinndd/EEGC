#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seed_online_labeled.py — SEED E4：在线有标签校准（08-eval §8.1.5）。

协议：
  - 单位 = clip（官方 trial）；测试被试随机 N 个 clip 的**标签**用于校准/更新，
    评估其余 clip；N=0 即 E2（zero-shot）；
  - 到达顺序随机、固定 seed，逐被试由 sha256(seed|subject) 派生；
  - 两种更新规则（预注册）：
      * retrain：源域全部 clip + 目标 N 个有标签 clip，重训 LDA（逐段特征）；
      * normalize：只用目标 N 个 clip 的**无标签**特征重估 μ/σ（分类器仍源域）——E3 的 clip 版参照；
  - 聚合：vote（clip 内多数投票，并列弃权 ITT 记错，主口径）/ feature_mean（次口径）；
  - 分类器固定 LDA(lsqr, shrinkage=auto)；特征 310-D log-bandpower。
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


def vote(preds, clips, y_c):
    out = []
    for c in clips:
        cnt = Counter(preds[c]); top = cnt.most_common()
        out.append(None if (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0])
    return ba_itt([y_c[c] for c in clips], out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="20261110,20261111,20261112")
    ap.add_argument("--n-grid", default="0,5,10,20,40")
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

    keys = list(zip(subjects.tolist(), sessions.tolist(), trials.tolist()))
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    order = sorted(groups)
    clip_idx = [np.asarray(groups[k]) for k in order]
    s_c = np.asarray([k[0] for k in order])
    y_c = np.asarray([Counter(y[ix]).most_common(1)[0][0] for ix in clip_idx])
    F_c = np.stack([F[ix].mean(axis=0) for ix in clip_idx])
    subj_clips = {s: np.array([i for i, k in enumerate(order) if k[0] == s]) for s in sorted(set(s_c))}
    print(f"segments={len(y)} clips={len(order)} subjects={len(subj_clips)}")

    def zstats(F0, idx):
        mu = F0[idx].mean(axis=0); sd = F0[idx].std(axis=0)
        return mu, np.where(sd < 1e-12, 1.0, sd)

    def run(n, seed):
        per = {r: {} for r in ("retrain", "normalize")}
        for s, clips in subj_clips.items():
            rng = np.random.default_rng(int(hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()[:16], 16))
            cal = rng.choice(clips, size=min(n, max(0, len(clips) - 5)), replace=False) if n > 0 else np.array([], dtype=int)
            ev = np.array([c for c in clips if c not in set(cal.tolist())])
            tr_clips = np.array([c for c in range(len(order)) if order[c][0] != s])
            tr_seg = np.concatenate([clip_idx[c] for c in tr_clips])
            cal_seg = np.concatenate([clip_idx[c] for c in cal]) if len(cal) else np.array([], dtype=int)
            ev_seg = np.concatenate([clip_idx[c] for c in ev])

            # normalize（只用目标无标签特征）
            mu_s, sd_s = zstats(F, tr_seg)
            if len(cal_seg):
                mu_t, sd_t = zstats(F, cal_seg)
            else:
                mu_t, sd_t = mu_s, sd_s
            Fn = (F - mu_t) / sd_t
            Fn_src = (F[tr_seg] - mu_s) / sd_s
            clf_n = LDA(solver="lsqr", shrinkage="auto"); clf_n.fit(Fn_src, y[tr_seg])
            pred_by_clip = {}
            for c in ev:
                ix = clip_idx[c]
                pred_by_clip[c] = clf_n.predict(Fn[ix])
            # feature_mean 必须训练在 clip 均值上（不能拿段级分类器预测 clip 均值）
            clf_nf = LDA(solver="lsqr", shrinkage="auto")
            clf_nf.fit((F_c[tr_clips] - mu_s) / sd_s, y_c[tr_clips])
            per["normalize"][s] = {
                "vote": vote({c: pred_by_clip[c] for c in ev}, ev, y_c),
                "feature_mean": float(balanced_accuracy_score(
                    y_c[ev], clf_nf.predict((F_c[ev] - mu_t) / sd_t))),
            }

            # retrain：源域 + 目标 N 个有标签 clip
            X_tr = F[tr_seg]; yy_tr = y[tr_seg]
            X_tr_c = F_c[tr_clips]; yy_tr_c = y_c[tr_clips]
            if len(cal_seg):
                X_tr = np.concatenate([X_tr, F[cal_seg]]); yy_tr = np.concatenate([yy_tr, y[cal_seg]])
                X_tr_c = np.concatenate([X_tr_c, F_c[cal]]); yy_tr_c = np.concatenate([yy_tr_c, y_c[cal]])
            clf_r = LDA(solver="lsqr", shrinkage="auto"); clf_r.fit(X_tr, yy_tr)
            clf_rf = LDA(solver="lsqr", shrinkage="auto"); clf_rf.fit(X_tr_c, yy_tr_c)
            per["retrain"][s] = {
                "vote": vote({c: clf_r.predict(F[clip_idx[c]]) for c in ev}, ev, y_c),
                "feature_mean": float(balanced_accuracy_score(y_c[ev], clf_rf.predict(F_c[ev]))),
            }
        return {"n": n, "seed": seed, "rules": per}

    seeds = [int(x) for x in args.seeds.split(",")]
    grid = [int(x) for x in args.n_grid.split(",")]
    res = {"schema": "seed_online_labeled/v1", "manifest": args.manifest,
           "n_segments": int(len(y)), "n_clips": len(order), "n_subjects": len(subj_clips),
           "protocol": "E4 online labeled calibration (clip unit, random arrival)",
           "curve": [run(n, sd) for n in grid for sd in seeds]}
    (out / "online.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                     encoding="utf-8")

    def mean_over(rule, key, n):
        vals = []
        for r in res["curve"]:
            if r["n"] != n:
                continue
            vals.append(float(np.mean([r["rules"][rule][s][key] for s in r["rules"][rule]])))
        return float(np.mean(vals)), [round(v, 3) for v in vals]

    lines = ["# SEED E4 · 在线有标签校准（clip 单位）", "",
             f"manifest: `{args.manifest}`；clips={len(order)}；seeds={seeds}", "",
             "| N（有标签 clip） | retrain vote | retrain fm | normalize vote | normalize fm |",
             "|---:|---:|---:|---:|---:|"]
    for n in grid:
        rv, rvs = mean_over("retrain", "vote", n)
        rf, _ = mean_over("retrain", "feature_mean", n)
        nv, _ = mean_over("normalize", "vote", n)
        nf, _ = mean_over("normalize", "feature_mean", n)
        lines.append(f"| {n} | {rv:.4f}（{rvs}） | {rf:.4f} | {nv:.4f} | {nf:.4f} |")
    (out / "online.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = {"schema": "process/v1", "arm": "E4", "run_dir": str(out), "deterministic": True,
            "tool": "tools/seed_online_labeled.py",
            "inputs": {"manifest": args.manifest, "seeds": seeds, "n_grid_clips": grid},
            "protocol": {"tier": "E4_online_labeled", "unit": "clip",
                         "aggregation_primary": "vote", "aggregation_secondary": "feature_mean"},
            "labels": {"used_source": True, "used_target": max(grid), "used_target_unit": "clip",
                       "selection_used_target": False, "test_used_for_selection": False,
                       "transductive_features": True,
                       "note": "E4：目标 N 个 clip 标签用于 retrain；normalize 只用特征；逐点见 online.json"},
            "records": {"online_json": "online.json", "online_md": "online.md"}}
    (out / "process.json").write_text(json.dumps(proc, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
    print("\n".join(lines[3:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
