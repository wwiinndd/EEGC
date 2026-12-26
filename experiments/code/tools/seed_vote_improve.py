#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seed_vote_improve.py — 不改模型，只改 clip 内聚合与弃权（SEED，E3+E4 N=20）。

对每个 eval clip 的段级 LDA decision scores，比较：
  - vote：段预测多数投票（并列弃权）；
  - prob_mean：段 softmax 概率平均（温度在源域上拟合）；
  - weighted：按段 margin 加权的概率平均；
  - score_mean：decision score 平均。
弃权：clip 级 top1−top2 归一化 margin < τ；τ 在源域内层选择（BP 最大化，coverage≥0.8）。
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipelines"))
from subset_any import load_subset_any  # noqa: E402
from primitives import bandpass_epochs  # noqa: E402

BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
SFREQ = 200.0
TAUS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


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
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    m, X, y, subj, sess, tid, _ = load_subset_any(Path(args.manifest))
    X = np.asarray(X, dtype=np.float64); subj = np.asarray(subj); sess = np.asarray(sess)
    trials = []
    with open(Path(m["source"]["meta"]["path"]), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            trials.append(int(row["trial"]))
    trials = np.asarray(trials)
    F = np.concatenate([np.log(np.var(bandpass_epochs(X, SFREQ, b), axis=-1) + 1e-12) for b in BANDS], axis=1)
    keys = list(zip(subj.tolist(), sess.tolist(), trials.tolist()))
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    order = sorted(groups); clip_idx = [np.asarray(groups[k]) for k in order]
    s_c = np.asarray([k[0] for k in order])
    y_c = np.asarray([Counter(y[ix]).most_common(1)[0][0] for ix in clip_idx])
    subj_clips = {s: np.array([i for i, k in enumerate(order) if k[0] == s]) for s in sorted(set(s_c))}
    # E3 归一化
    Fn = np.empty_like(F)
    for s in sorted(set(subj)):
        ix = subj == s
        mu = F[ix].mean(axis=0); sd = F[ix].std(axis=0); sd = np.where(sd < 1e-12, 1.0, sd)
        Fn[ix] = (F[ix] - mu) / sd
    print(f"segments={len(y)} clips={len(order)} subjects={len(subj_clips)}")

    def clip_scores(clf, clips, method, T):
        out = {}
        for c in clips:
            sc = clf.decision_function(Fn[clip_idx[c]])  # (k,3)
            p = softmax(sc / T)
            if method == "vote":
                pred = np.argmax(sc, axis=1)
                cnt = Counter(pred); top = cnt.most_common()
                if len(top) > 1 and top[0][1] == top[1][1]:
                    out[c] = (None, 0.0)
                else:
                    out[c] = (int(top[0][0]), 1.0)
            elif method == "prob_mean":
                q = p.mean(axis=0)
                out[c] = (int(np.argmax(q)), float(np.sort(q)[-1] - np.sort(q)[-2]))
            elif method == "weighted":
                w = np.sort(p, axis=1)[:, -1] - np.sort(p, axis=1)[:, -2]
                q = (p * w[:, None]).sum(axis=0) / max(w.sum(), 1e-9)
                out[c] = (int(np.argmax(q)), float(np.sort(q)[-1] - np.sort(q)[-2]))
            elif method == "score_mean":
                q = sc.mean(axis=0)
                out[c] = (int(np.argmax(q)), float(np.sort(q)[-1] - np.sort(q)[-2]))
        return out

    def fit_T(clf, src_clips):
        """在源域 clip 上拟合温度 T（最小化 NLL）。"""
        Xs = [clf.decision_function(Fn[clip_idx[c]]) for c in src_clips]
        ys = [np.array([classes.index(str(y[i])) for i in clip_idx[c]]) for c in src_clips]
        best = (1e18, 1.0)
        for T in (0.5, 1.0, 2.0, 4.0, 8.0):
            nll = 0.0
            for sc, yy in zip(Xs, ys):
                z = sc / T
                z = z - z.max(axis=1, keepdims=True)
                p = np.exp(z); p = p / p.sum(axis=1, keepdims=True)
                nll -= float(np.log(p[np.arange(len(yy)), yy] + 1e-12).sum())
            if nll < best[0]:
                best = (nll, T)
        return best[1]

    classes = sorted(set(y.tolist()))
    seeds = [int(x) for x in args.seeds.split(",")]
    methods = ["vote", "prob_mean", "weighted", "score_mean"]
    results = {mth: [] for mth in methods}
    for seed in seeds:
        for s, clips in subj_clips.items():
            rng = np.random.default_rng(int(hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()[:16], 16))
            cal = rng.choice(clips, size=min(args.n, max(0, len(clips) - 5)), replace=False)
            ev = np.array([c for c in clips if c not in set(cal.tolist())])
            tr_clips = np.array([c for c in range(len(order)) if s_c[c] != s])
            tr_seg = np.concatenate([clip_idx[c] for c in tr_clips])
            cal_seg = np.concatenate([clip_idx[c] for c in cal])
            clf = LDA(solver="lsqr", shrinkage="auto")
            clf.fit(np.concatenate([Fn[tr_seg], Fn[cal_seg]]), np.concatenate([y[tr_seg], y[cal_seg]]))
            T = fit_T(clf, tr_clips)
            for mth in methods:
                cs = clip_scores(clf, ev, mth, T)
                yt = [y_c[c] for c in ev]
                yp = [clf.classes_[v[0]] if v[0] is not None else None for v in cs.values()]
                margins = [v[1] for v in cs.values()]
                for tau in TAUS:
                    dec = [p if (p is not None and mg >= tau) else None for p, mg in zip(yp, margins)]
                    results[mth].append({"seed": seed, "subject": s, "tau": tau,
                                         "ba_itt": ba_itt(yt, dec),
                                         "coverage": float(np.mean([p is not None for p in dec]))})
    # τ 选择：只在**源域 clip**上选（用源域标签；不使用目标标签选 τ）
    agg = {}
    for mth in methods:
        picks = []
        for seed in seeds:
            for s, clips in subj_clips.items():
                rng = np.random.default_rng(int(hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()[:16], 16))
                cal = rng.choice(clips, size=min(args.n, max(0, len(clips) - 5)), replace=False)
                tr_clips = np.array([c for c in range(len(order)) if s_c[c] != s])
                tr_seg = np.concatenate([clip_idx[c] for c in tr_clips])
                cal_seg = np.concatenate([clip_idx[c] for c in cal])
                clf = LDA(solver="lsqr", shrinkage="auto")
                clf.fit(np.concatenate([Fn[tr_seg], Fn[cal_seg]]), np.concatenate([y[tr_seg], y[cal_seg]]))
                T = fit_T(clf, tr_clips)
                src = clip_scores(clf, tr_clips, mth, T)
                yt_src = [y_c[c] for c in tr_clips]
                best = None
                for tau in TAUS:
                    dec = [clf.classes_[v[0]] if (v[0] is not None and v[1] >= tau) else None
                           for v in src.values()]
                    cov = float(np.mean([p is not None for p in dec]))
                    ba = ba_itt(yt_src, dec)
                    if cov >= 0.8 and (best is None or ba > best[1]):
                        best = (tau, ba, cov)
                if best is None:
                    best = (0.0, ba_itt(yt_src, [clf.classes_[v[0]] if v[0] is not None else None
                                                 for v in src.values()]), 1.0)
                picks.append({"seed": seed, "subject": s, "tau": best[0]})
        agg[mth] = {"tau_mean": float(np.mean([p["tau"] for p in picks])),
                    "tau_per": picks}
    # 用源域选出的 τ 评估目标
    for mth in methods:
        rows = []
        for seed in seeds:
            for s, clips in subj_clips.items():
                rng = np.random.default_rng(int(hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()[:16], 16))
                cal = rng.choice(clips, size=min(args.n, max(0, len(clips) - 5)), replace=False)
                ev = np.array([c for c in clips if c not in set(cal.tolist())])
                tr_clips = np.array([c for c in range(len(order)) if s_c[c] != s])
                tr_seg = np.concatenate([clip_idx[c] for c in tr_clips])
                cal_seg = np.concatenate([clip_idx[c] for c in cal])
                clf = LDA(solver="lsqr", shrinkage="auto")
                clf.fit(np.concatenate([Fn[tr_seg], Fn[cal_seg]]), np.concatenate([y[tr_seg], y[cal_seg]]))
                T = fit_T(clf, tr_clips)
                tau = next(p["tau"] for p in agg[mth]["tau_per"] if p["seed"] == seed and p["subject"] == s)
                cs = clip_scores(clf, ev, mth, T)
                yt = [y_c[c] for c in ev]
                dec = [clf.classes_[v[0]] if (v[0] is not None and v[1] >= tau) else None for v in cs.values()]
                rows.append({"seed": seed, "subject": s, "tau": tau,
                             "ba_itt": ba_itt(yt, dec),
                             "coverage": float(np.mean([p is not None for p in dec]))})
        agg[mth]["eval"] = {"ba_itt": float(np.mean([r["ba_itt"] for r in rows])),
                            "coverage": float(np.mean([r["coverage"] for r in rows])),
                            "per_subject": {r["subject"]: round(r["ba_itt"], 4) for r in rows}}
    res = {"schema": "seed_vote_improve/v1", "manifest": args.manifest, "n": args.n, "seeds": seeds,
           "temperature_fit": "source clips (NLL grid)", "results": agg}
    (out / "vote_improve.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# SEED 段级→clip 聚合改进（E3+E4 N=20）", "",
             "| method | τ（源域选） | BA(ITT) | coverage |", "|---|---:|---:|---:|"]
    for mth, a in agg.items():
        e = a["eval"]
        lines.append(f"| {mth} | {a['tau_mean']:.2f} | {e['ba_itt']:.4f} | {e['coverage']:.4f} |")
    (out / "vote_improve.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = {"schema": "process/v1", "arm": "E4", "variant": "vote_aggregation", "run_dir": str(out),
            "deterministic": False, "tool": "tools/seed_vote_improve.py",
            "inputs": {"manifest": args.manifest, "seeds": seeds, "n_calibration_clips": args.n},
            "protocol": {"tier": "E4_online_labeled", "variant": "normalize_retrain_aggregation",
                         "unit": "clip", "aggregation_primary": "vote"},
            "labels": {"used_source": True, "used_target": args.n, "used_target_unit": "clip",
                       "selection_used_target": False, "test_used_for_selection": False,
                       "transductive_features": True},
            "records": {"vote_improve_json": "vote_improve.json", "vote_improve_md": "vote_improve.md"}}
    (out / "process.json").write_text(json.dumps(proc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n".join(lines[3:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
