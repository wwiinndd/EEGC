#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seed_combined_etest.py — E3+E4 组合的跨 manifest 确认（G-dev 训练 → E-test）。

协议（08-eval §8.1.6，预注册）：
  - 源域：G-dev 全部被试（逐被试 z-score，用各自无标签段）；
  - 目标：E-test 每个被试，用自己的全部无标签段做 z-score；
  - 每个目标被试随机 N=20 个 clip 的标签，与源域一起重训 LDA；
  - 评估该被试剩余 clip（25 个）；seed 3 个；vote/feature_mean 都报。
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


def ba_itt(y_true, y_pred):
    vals = []
    for c in sorted(set(y_true)):
        m = np.asarray(y_true) == c
        vals.append(float(np.mean([p == c for p, mm in zip(y_pred, m) if mm])))
    return float(np.mean(vals))


def load_F(manifest):
    m, X, y, subj, sess, tid, _ = load_subset_any(Path(manifest))
    X = np.asarray(X, dtype=np.float64)
    trials = []
    with open(Path(m["source"]["meta"]["path"]), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            trials.append(int(row["trial"]))
    F = np.concatenate([np.log(np.var(bandpass_epochs(X, SFREQ, b), axis=-1) + 1e-12) for b in BANDS], axis=1)
    subj = np.asarray(subj); sess = np.asarray(sess); trials = np.asarray(trials)
    keys = list(zip(subj.tolist(), sess.tolist(), trials.tolist()))
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    order = sorted(groups); clip_idx = [np.asarray(groups[k]) for k in order]
    s_c = np.asarray([k[0] for k in order])
    y_c = np.asarray([Counter(y[ix]).most_common(1)[0][0] for ix in clip_idx])
    Fn = np.empty_like(F)
    for s in sorted(set(subj)):
        idx = np.where(subj == s)[0]
        mu = F[idx].mean(axis=0); sd = F[idx].std(axis=0); sd = np.where(sd < 1e-12, 1.0, sd)
        Fn[idx] = (F[idx] - mu) / sd
    return {"F": Fn, "y": np.asarray(y), "subj": subj, "clip_idx": clip_idx,
            "s_c": s_c, "y_c": y_c, "subj_clips": {s: np.array([i for i, k in enumerate(order) if k[0] == s])
                                                   for s in sorted(set(s_c))}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-manifest", required=True)
    ap.add_argument("--test-manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="20261110,20261111,20261112")
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    tr = load_F(args.train_manifest); te = load_F(args.test_manifest)
    tr_seg = np.concatenate([tr["clip_idx"][c] for c in range(len(tr["clip_idx"]))])
    tr_c = np.arange(len(tr["clip_idx"]))
    Fn_tr_c = np.stack([tr["F"][ix].mean(axis=0) for ix in tr["clip_idx"]])
    seeds = [int(x) for x in args.seeds.split(",")]
    print(f"train: {len(tr['y'])} seg / {len(tr['clip_idx'])} clips; test: {len(te['y'])} seg / {len(te['clip_idx'])} clips")

    per_seed = []
    for seed in seeds:
        per_vote, per_fm = {}, {}
        for s, clips in te["subj_clips"].items():
            rng = np.random.default_rng(int(hashlib.sha256(f"{seed}|{s}".encode()).hexdigest()[:16], 16))
            cal = rng.choice(clips, size=min(args.n, max(0, len(clips) - 5)), replace=False)
            ev = np.array([c for c in clips if c not in set(cal.tolist())])
            cal_seg = np.concatenate([te["clip_idx"][c] for c in cal])
            X_tr = np.concatenate([tr["F"][tr_seg], te["F"][cal_seg]])
            y_tr = np.concatenate([tr["y"][tr_seg], te["y"][cal_seg]])
            clf = LDA(solver="lsqr", shrinkage="auto"); clf.fit(X_tr, y_tr)
            preds = []
            for c in ev:
                p = clf.predict(te["F"][te["clip_idx"][c]])
                cnt = Counter(p); top = cnt.most_common()
                preds.append(None if (len(top) > 1 and top[0][1] == top[1][1]) else top[0][0])
            per_vote[s] = ba_itt([te["y_c"][c] for c in ev], preds)
            Fn_te_c = np.stack([te["F"][ix].mean(axis=0) for ix in te["clip_idx"]])
            clf_fm = LDA(solver="lsqr", shrinkage="auto")
            clf_fm.fit(np.concatenate([Fn_tr_c, Fn_te_c[cal]]), np.concatenate([tr["y_c"][tr_c], te["y_c"][cal]]))
            per_fm[s] = float(balanced_accuracy_score(te["y_c"][ev], clf_fm.predict(Fn_te_c[ev])))
        per_seed.append({"seed": seed,
                         "vote": {"mean": float(np.mean(list(per_vote.values()))),
                                  "per_subject": {k: round(float(v), 4) for k, v in per_vote.items()}},
                         "feature_mean": {"mean": float(np.mean(list(per_fm.values()))),
                                          "per_subject": {k: round(float(v), 4) for k, v in per_fm.items()}}})
    res = {"schema": "seed_combined_etest/v1", "train_manifest": args.train_manifest,
           "test_manifest": args.test_manifest, "n_calibration_clips": args.n,
           "n_test_clips": len(te["clip_idx"]), "n_subjects": len(te["subj_clips"]),
           "protocol": "E3 normalization + E4 retrain N=20 clips (pre-registered)",
           "results": per_seed}
    (out / "etest.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# SEED E-test 确认：E3+E4 组合（N=20）", "",
             f"train: `{args.train_manifest}`；test: `{args.test_manifest}`", "",
             "| seed | vote | feature_mean |", "|---:|---:|---:|"]
    for r in per_seed:
        lines.append(f"| {r['seed']} | {r['vote']['mean']:.4f} | {r['feature_mean']['mean']:.4f} |")
    vm = float(np.mean([r["vote"]["mean"] for r in per_seed]))
    fm = float(np.mean([r["feature_mean"]["mean"] for r in per_seed]))
    lines += ["", f"3 seeds 均值：vote **{vm:.4f}**，feature_mean **{fm:.4f}**"]
    (out / "etest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    proc = {"schema": "process/v1", "arm": "E4", "variant": "combined_E3+E4_etest", "run_dir": str(out),
            "deterministic": False, "tool": "tools/seed_combined_etest.py",
            "inputs": {"train_manifest": args.train_manifest, "test_manifest": args.test_manifest,
                       "seeds": seeds, "n_calibration_clips": args.n},
            "protocol": {"tier": "E4_online_labeled", "variant": "normalize_then_retrain",
                         "unit": "clip", "aggregation_primary": "vote",
                         "aggregation_secondary": "feature_mean"},
            "labels": {"used_source": True, "used_target": args.n, "used_target_unit": "clip",
                       "selection_used_target": False, "test_used_for_selection": False,
                       "transductive_features": True,
                       "note": "确认性 E-test：N=20 预注册；评估剩余 clip"},
            "records": {"etest_json": "etest.json", "etest_md": "etest.md"}}
    (out / "process.json").write_text(json.dumps(proc, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n".join(lines[3:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
